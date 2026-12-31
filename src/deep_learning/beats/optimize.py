"""Train independent 3-second BEATs candidates on the fixed course train/val splits."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from math import cos, pi
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn

from src.deep_learning.beats.beats_classifier import BEATsClassifier, FullBEATsClassifier
from src.deep_learning.beats.beats_encoder import BEATsEncoder, CHECKPOINT_NAME, CHECKPOINT_SHA256
from src.deep_learning.beats.full_training import waveform_batches
from src.deep_learning.common import (
    class_ids, configure, evaluate, load_model, read_split, reset_peak, resources,
    save_model, sync, write_json, write_rows,
)
from vendor.beats.BEATs import BEATs, BEATsConfig


@dataclass(frozen=True)
class Recipe:
    init: str
    seed: int
    epochs: int
    encoder_lr: float
    head_lr: float
    gain_db: float
    speed_delta: float
    weight_power: float
    smoothing: float


RECIPES = {
    "continue": Recipe("baseline", 4101, 14, 9e-6, 8e-5, 12, .045, 0., .025),
    "augmented": Recipe("official", 4102, 18, 2.5e-5, 2e-4, 10, .035, 0., .025),
    "balanced": Recipe("official", 4103, 18, 3e-5, 2e-4, 15, .065, .25, .035),
}
BATCH = 16
SEARCH = Path("results/beats_search")


def build(checkpoint):
    cfg = BEATsConfig(checkpoint["encoder_config"])
    backbone = BEATs(cfg)
    model = FullBEATsClassifier(backbone, BEATsClassifier(cfg.encoder_embed_dim, len(checkpoint["labels"])))
    model.load_state_dict(checkpoint["model"])
    model.backbone.encoder.layerdrop = 0.
    return model


def audio_augmentation(wave, mask, recipe):
    # No filename, session, distance or direction is a model feature.
    n, width = wave.shape
    valid = (~mask).sum(1, keepdim=True)
    center = (valid - 1) * .5
    def signed_uniform():
        return 2 * torch.rand((n, 1), device=wave.device) - 1
    rate = 1 + recipe.speed_delta * signed_uniform()
    shift = torch.minimum(valid * .06, torch.full_like(center, 1800)) * signed_uniform()
    position = (torch.arange(width, device=wave.device)[None, :] - center - shift) * rate + center
    within = (position >= 0) & (position <= valid - 1)
    position = position.clamp(0, width - 1)
    lo = position.long()
    hi = (lo + 1).clamp_max(width - 1)
    adjusted = torch.lerp(wave.gather(1, lo), wave.gather(1, hi), position-lo)
    gain = torch.exp(signed_uniform() * (recipe.gain_db * 0.11512925465))
    return (adjusted * gain).masked_fill(~within | mask, 0.), mask


def batches(root, split, labels, device, seed=0, shuffle=False):
    args = SimpleNamespace(audio_workers=4, full_batch_size=BATCH, seed=seed)
    return waveform_batches(root, split, labels, args, device, shuffle=shuffle)


def ranking(metrics):
    return (metrics["val_accuracy"], metrics["val_macro_f1"], -metrics["val_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("recipe", choices=RECIPES)
    args = parser.parse_args()
    root = args.root.resolve()
    name = args.recipe
    recipe = RECIPES[name]
    configure(recipe.seed, 3)
    device = torch.device("cuda")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Each candidate requires one visible BF16 GPU.")
    directory = root / SEARCH / name
    train, val = (read_split(root, split) for split in ("train", "val"))
    labels = sorted({r["label"] for r in train})
    model_dir = root / "models/beats"
    head_ckpt = load_model(model_dir / "beats_frozen.pth")
    if head_ckpt["labels"] != labels or head_ckpt["source_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("Training labels or pretrained weights do not match.")
    if recipe.init == "baseline":
        previous = load_model(model_dir / "beats_full.pth")
        for key in ("labels", "source_sha256", "split_signature"):
            if previous[key] != head_ckpt[key]:
                raise ValueError(f"Incompatible original full model: {key}")
        model = build(previous)
        del previous
    else:
        encoder = BEATsEncoder(model_dir / CHECKPOINT_NAME)
        head = BEATsClassifier(encoder.embedding_dim, len(labels))
        head.load_state_dict(head_ckpt["model"])
        encoder.backbone.encoder.layerdrop = 0.
        model = FullBEATsClassifier(encoder.backbone, head)
    model.requires_grad_(True).to(device)
    trainable = sum(p.numel() for p in model.parameters())
    start = perf_counter()
    train_loader = batches(root, train, labels, device, recipe.seed, shuffle=True)
    val_loader = batches(root, val, labels, device)
    prep = perf_counter() - start
    counts = torch.bincount(class_ids(train, labels)).float()
    weights = (counts.mean() / counts).pow(recipe.weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=recipe.smoothing)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": recipe.encoder_lr},
        {"params": model.head.parameters(), "lr": recipe.head_lr},
    ], weight_decay=.01)
    steps = len(train_loader)
    warmup = steps
    def multiplier(step):
        if step < warmup:
            return .15 + .85 * step / warmup
        phase = (step - warmup) / (steps * recipe.epochs - warmup)
        return .08 + .92 * (1 + cos(pi * phase)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    best = None
    curve = []
    reset_peak(device)
    sync(device)
    start = perf_counter()
    for epoch in range(1, recipe.epochs+1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for wave, mask, targets in train_loader:
            wave, mask = audio_augmentation(wave.to(device), mask.to(device), recipe)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(wave, mask), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * len(targets)
        result = evaluate(model, val_loader, device, len(labels))
        row = dict(epoch=epoch, train_loss=loss_sum.item()/len(train),
                   val_accuracy=result["accuracy"], val_macro_f1=result["macro_f1"], val_loss=result["loss"])
        curve.append(row)
        if best is None or ranking(row) > ranking(best):
            best = row
            save_model(directory / "best.pth", {
                "model": model.state_dict(), "labels": labels, "encoder_config": vars(model.backbone.cfg),
                "source_sha256": CHECKPOINT_SHA256, "split_signature": head_ckpt["split_signature"],
            })
        write_rows(directory / "curve.csv", row.keys(), curve)
        print(f"{name} {epoch:2d}/{recipe.epochs} val_acc={row['val_accuracy']:.4f} "
              f"val_F1={row['val_macro_f1']:.4f} best_epoch={best['epoch']}", flush=True)
    write_json(directory / "run.json", dict(recipe=asdict(recipe), best_epoch=best, batch_size=BATCH,
               precision="bf16", input_seconds=3, training_seconds=perf_counter()-start,
               feature_preparation_seconds=prep, trainable_parameters=trainable,
               train_rows=len(train), validation_rows=len(val), **resources(device)))


if __name__ == "__main__":
    main()
