"""Run the frozen, final-block and full-parameter BEATs experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

import src.audio as audio
from src.deep_learning.beats import beats_encoder
from src.deep_learning.beats.beats_classifier import BEATsClassifier, BEATsPredictor, LastBlockClassifier
from src.deep_learning.beats.beats_encoder import (
    CHECKPOINT_NAME, UPSTREAM_REVISION, BEATsEncoder, waveform_input,
)
from src.deep_learning.common import (
    SPLITS, atomic_write, best_epoch, cache_signature, class_ids, configure, evaluate, fit,
    load_model, loader, measure_latency, output_curve, parse_model_args, positive, read_split, reset_peak,
    resolve_device, resources, save_model, sync, write_json, write_predictions,
)


def prepare(path):
    return waveform_input(audio.load_audio(path))


def cached_features(root, encoder, rows, args, device):
    preprocessing = hashlib.sha256(Path(audio.__file__).read_bytes())
    preprocessing.update(Path(beats_encoder.__file__).read_bytes())
    signature = cache_signature(root, f"beats-v1:{encoder.checkpoint_sha256}:{preprocessing.hexdigest()}")
    folder = root / "data" / "processed" / "beats" / signature
    result = {}
    for split, samples in rows.items():
        cache = folder / f"{split}.npz"
        extraction_log = folder / f"{split}.json"
        if cache.is_file() and extraction_log.is_file():
            print(f"BEATs: reuse {split} representations ({len(samples)} files)", flush=True)
        else:
            print(f"BEATs: extract {split} representations ({len(samples)} files)", flush=True)
            pools, prefixes, masks = [], [], []
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.audio_workers) as pool, torch.no_grad():
                for offset in range(0, len(samples), args.extract_batch_size):
                    batch = samples[offset:offset + args.extract_batch_size]
                    signals, padding = zip(*pool.map(prepare, (root / row["path"] for row in batch)))
                    pooled, prefix, token_padding = encoder.with_last_block_input(
                        torch.from_numpy(np.stack(signals)).to(device),
                        torch.from_numpy(np.stack(padding)).to(device),
                    )
                    if not bool(torch.isfinite(pooled).all()):
                        raise FloatingPointError("BEATs 编码器输出包含非有限值。")
                    pools.append(pooled.cpu().numpy())
                    prefixes.append(prefix.cpu().numpy())
                    masks.append(token_padding.cpu().numpy())
                    if (offset // args.extract_batch_size + 1) % 20 == 0:
                        print(f"  {min(offset + len(batch), len(samples))}/{len(samples)}", flush=True)
            atomic_write(
                cache, lambda stream: np.savez(
                    stream, pooled=np.concatenate(pools), prefix=np.concatenate(prefixes),
                    padding=np.concatenate(masks),
                ), binary=True,
            )
            write_json(
                extraction_log, {
                    "seconds": time.perf_counter() - started,
                    "samples": len(samples),
                    "batch_size": args.extract_batch_size,
                    "precision": "fp32",
                    **resources(device),
                },
            )
        with np.load(cache, allow_pickle=False) as saved, extraction_log.open(encoding="utf-8") as stream:
            result[split] = {
                "pooled": torch.from_numpy(saved["pooled"]),
                "prefix": torch.from_numpy(saved["prefix"]),
                "padding": torch.from_numpy(saved["padding"]),
                "extraction": json.load(stream),
            }
    return result


def run_variant(root, args, device, rows, encoder, cached, variant, extraction_seconds, extraction_resources):
    configure(args.seed, args.threads)
    training_split_sha = cache_signature(root, "beats-splits-v1")
    labels = sorted({row["label"] for row in rows["train"]})
    head = BEATsClassifier(encoder.embedding_dim, len(labels)).to(device)
    directory = root / "models" / "beats"
    frozen_path = directory / "beats_frozen.pth"
    if variant == "partial":
        pretrained_head = load_model(frozen_path)
        if pretrained_head["labels"] != labels or pretrained_head.get("split_signature") != training_split_sha:
            raise ValueError("冻结分类头对应的数据划分与当前实验不一致。请重新运行冻结迁移实验。")
        head.load_state_dict(pretrained_head["model"])
        model = LastBlockClassifier(encoder, head).to(device)
        optimizer = AdamW([
            {"params": [param for param in model.block.parameters() if param.requires_grad],
             "lr": args.backbone_learning_rate},
            {"params": head.parameters(), "lr": args.partial_head_learning_rate},
        ], weight_decay=1e-3)
        fields = ("prefix", "padding")
        epochs, patience = args.partial_epochs, args.partial_patience
        batch_size, accumulation = args.partial_batch_size, args.accumulation
    else:
        model = head
        optimizer = AdamW(head.parameters(), lr=args.head_learning_rate, weight_decay=1e-3)
        fields = ("pooled",)
        epochs, patience = args.epochs, args.patience
        batch_size, accumulation = args.batch_size, 1

    batches = {
        part: loader(
            tuple(cached[part][key] for key in fields), class_ids(rows[part], labels),
            batch_size, device, args.seed if part == "train" else None,
        )
        for part in SPLITS
    }
    name = "beats_partial" if variant == "partial" else "beats"
    path = directory / f"beats_{variant}.pth"
    print(f"{name}: device={device} batch={batch_size} seed={args.seed}", flush=True)
    reset_peak(device)
    use_amp = args.amp and device.type == "cuda"
    state, curve, training_seconds = fit(
        model, batches["train"], batches["val"], device, len(labels), optimizer,
        epochs=epochs, patience=patience, amp=use_amp, accumulation=accumulation, clip_grad=3.0,
    )
    train_resources = resources(device)
    save_model(path, {
        "model": state,
        "labels": labels,
        "source_sha256": encoder.checkpoint_sha256,
        "split_signature": training_split_sha,
    })
    output_curve(root, "beats", name, curve)
    model.load_state_dict(state)
    sync(device)
    started = time.perf_counter()
    test = evaluate(model, batches["test"], device, len(labels))
    sync(device)
    test_seconds = time.perf_counter() - started
    write_predictions(root, name, rows["test"], labels, test["predicted"], test["scores"])

    predictor = BEATsPredictor(root, variant, device)
    paths = [row["path"] for row in rows["test"][: min(args.latency_samples, len(rows["test"]))]]
    waveforms = [audio.load_audio(root / path) for path in paths]
    latency = measure_latency(predictor.predict_waveform, waveforms, device)
    checkpoint_bytes = (directory / CHECKPOINT_NAME).stat().st_size
    log = {
        "model": name,
        "strategy": "last_transformer_block_and_head" if variant == "partial" else "frozen_offline_embeddings",
        "code_revision": UPSTREAM_REVISION,
        "checkpoint_sha256": encoder.checkpoint_sha256,
        "seed": args.seed,
        "split_signature": training_split_sha,
        "batch_size": batch_size,
        "effective_batch_size": batch_size * accumulation,
        "extraction_batch_size": args.extract_batch_size,
        "amp": use_amp,
        "precision": (
            "bf16" if use_amp and torch.cuda.is_bf16_supported() else "fp16" if use_amp else "fp32"
        ),
        "extraction_precision": "fp32",
        "epochs_completed": len(curve),
        "epochs_requested": epochs,
        "patience": patience,
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
        "feature_preparation_seconds": extraction_seconds,
        "original_feature_extraction": {part: cached[part]["extraction"] for part in SPLITS},
        "current_extraction_resources": extraction_resources,
        "training_seconds": training_seconds,
        "test_batch_seconds": test_seconds,
        "model_bytes": path.stat().st_size + checkpoint_bytes,
        "task_weights_bytes": path.stat().st_size,
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_loss": test["loss"],
        "inference_scope": "batch size 1, decoded waveform to class score",
        "best_epoch": best_epoch(curve),
        **train_resources,
        **latency,
    }
    write_json(root / "results" / "experiments" / f"{name}.json", log)
    print(f"{name}: test_accuracy={test['accuracy']:.4f} test_macro_f1={test['macro_f1']:.4f}", flush=True)
    return log["best_epoch"]


def train(args):
    root = args.root.resolve()
    device = resolve_device(args.device)
    configure(args.seed, args.threads)
    rows = {split: read_split(root, split) for split in SPLITS}
    directory = root / "models" / "beats"
    if args.variant == "full":
        from src.deep_learning.beats.full_training import run_full

        publish_selection(root, {"full": run_full(root, args, device, rows)})
        return
    reset_peak(device)
    started = time.perf_counter()
    encoder = BEATsEncoder(directory / CHECKPOINT_NAME).to(device).eval()
    cached = cached_features(root, encoder, rows, args, device)
    sync(device)
    extraction_seconds = time.perf_counter() - started
    extraction_resources = resources(device)
    variants = ("frozen", "partial") if args.variant == "both" else (args.variant,)
    validation = {}
    for variant in variants:
        validation[variant] = run_variant(
            root, args, device, rows, encoder, cached, variant, extraction_seconds, extraction_resources,
        )
    publish_selection(root, validation)


def publish_selection(root, validation):
    signature = cache_signature(root, "beats-splits-v1")
    for variant in ("frozen", "partial", "full"):
        experiment = "beats" if variant == "frozen" else f"beats_{variant}"
        path = root / "results" / "experiments" / f"{experiment}.json"
        if variant not in validation and path.is_file():
            with path.open(encoding="utf-8") as stream:
                prior = json.load(stream)
            if prior.get("split_signature") == signature:
                validation[variant] = prior["best_epoch"]
    selected = max(validation, key=lambda name: (validation[name]["val_macro_f1"], -validation[name]["val_loss"]))
    write_json(
        root / "models" / "beats" / "selected.json",
        {"variant": selected, "rule": "max_val_macro_f1_then_min_val_loss", "validation": validation},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--variant", choices=("frozen", "partial", "both", "full"), default="frozen")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--audio-workers", type=positive, default=4)
    parser.add_argument("--latency-samples", type=positive, default=30)
    parser.add_argument("--extract-batch-size", type=positive, default=24)
    parser.add_argument("--batch-size", type=positive, default=64)
    parser.add_argument("--epochs", type=positive, default=45)
    parser.add_argument("--patience", type=positive, default=9)
    parser.add_argument("--head-learning-rate", type=float, default=0.002)
    parser.add_argument("--partial-batch-size", type=positive, default=16)
    parser.add_argument("--partial-epochs", type=positive, default=12)
    parser.add_argument("--partial-patience", type=positive, default=5)
    parser.add_argument("--full-batch-size", type=positive, default=16)
    parser.add_argument("--full-epochs", type=positive, default=12)
    parser.add_argument("--full-patience", type=positive, default=5)
    parser.add_argument("--partial-head-learning-rate", type=float, default=0.0003)
    parser.add_argument("--backbone-learning-rate", type=float, default=0.00002)
    parser.add_argument("--accumulation", type=positive, default=1)
    parser.add_argument("--amp", action="store_true")
    train(parse_model_args(parser, "beats.yaml"))


if __name__ == "__main__":
    main()
