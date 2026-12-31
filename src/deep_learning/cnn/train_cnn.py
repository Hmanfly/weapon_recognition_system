"""Train and evaluate paired CNN experiments against the fixed course split."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

from src.audio import load_audio
from src.deep_learning.common import (
    SPLITS, atomic_write, best_epoch, class_ids, configure, evaluate, fit, loader,
    measure_latency, output_curve, parse_model_args, positive, read_split, reset_peak, resolve_device,
    resources, save_model, sync, write_json, write_predictions,
)
from src.deep_learning.cnn.cnn_dataset import cached_log_mels, mask_time_frequency
from src.deep_learning.cnn.cnn_model import AudioCNN, CNNPredictor


def run_variant(root, args, device, rows, raw_mels, feature_seconds, variant):
    configure(args.seed, args.threads)
    name = f"cnn_{variant}"
    print(f"{name}: device={device} batch={args.batch_size} seed={args.seed}", flush=True)
    labels = sorted({row["label"] for row in rows["train"]})
    mean = float(raw_mels["train"].mean().item())
    std = max(float(raw_mels["train"].std().item()), 1e-6)
    batches = {
        part: loader(
            ((raw_mels[part] - mean) / std,), class_ids(rows[part], labels), args.batch_size,
            device, args.seed if part == "train" else None,
        )
        for part in SPLITS
    }
    reset_peak(device)
    model = AudioCNN(len(labels)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    use_amp = args.amp and device.type == "cuda"
    state, curve, training_seconds = fit(
        model, batches["train"], batches["val"], device, len(labels), optimizer,
        epochs=args.epochs, patience=args.patience, amp=use_amp,
        augment=mask_time_frequency if variant == "augment" else None,
        accumulation=args.accumulation,
    )
    train_resources = resources(device)
    directory = root / "models" / "cnn"
    path = directory / f"{name}.pth"
    save_model(path, {"model": state, "labels": labels, "input_mean": mean, "input_std": std})
    output_curve(root, "cnn", name, curve)
    model.load_state_dict(state)
    sync(device)
    started = time.perf_counter()
    test = evaluate(model, batches["test"], device, len(labels))
    sync(device)
    test_seconds = time.perf_counter() - started
    write_predictions(root, name, rows["test"], labels, test["predicted"], test["scores"])
    predictor = CNNPredictor(root, variant, device)
    paths = [row["path"] for row in rows["test"][: min(args.latency_samples, len(rows["test"]))]]
    # The deployment benchmark starts with a decoded waveform and includes Log-Mel calculation.
    waveforms = [load_audio(root / path) for path in paths]
    latency = measure_latency(predictor.predict_waveform, waveforms, device)
    log = {
        "model": name,
        "strategy": "log_mel_2d_cnn",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "effective_batch_size": args.batch_size * args.accumulation,
        "amp": use_amp,
        "precision": (
            "bf16" if use_amp and torch.cuda.is_bf16_supported() else "fp16" if use_amp else "fp32"
        ),
        "augmentation": "training_only_time_frequency_masks" if variant == "augment" else "none",
        "epochs_completed": len(curve),
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "feature_preparation_seconds": feature_seconds,
        "training_seconds": training_seconds,
        "test_batch_seconds": test_seconds,
        "model_bytes": path.stat().st_size,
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
    started = time.perf_counter()
    raw_mels = cached_log_mels(root, rows, args.feature_workers)
    feature_seconds = time.perf_counter() - started
    variants = ("noaugment", "augment") if args.variant == "both" else (args.variant,)
    experiments = {}
    for variant in variants:
        experiments[variant] = run_variant(root, args, device, rows, raw_mels, feature_seconds, variant)
    selected = max(experiments, key=lambda name: (experiments[name]["val_macro_f1"], -experiments[name]["val_loss"]))
    directory = root / "models" / "cnn"
    model_path = directory / f"cnn_{selected}.pth"
    # Deploy the checkpoint selected by validation performance, independent of the test outputs.
    atomic_write(directory / "cnn_best.pth", lambda stream: stream.write(model_path.read_bytes()), binary=True)
    write_json(
        directory / "selected.json",
        {"variant": selected, "checkpoint": model_path.name, "rule": "max_val_macro_f1_then_min_val_loss", "validation": experiments},
    )
    predictor = CNNPredictor(root, device=device)
    embeddings = np.concatenate([
        predictor.embeddings_from_log_mels(batch) for batch in raw_mels["train"].split(args.batch_size)
    ])
    atomic_write(
        root / "data" / "processed" / "cnn" / "train_embeddings.npz",
        lambda stream: np.savez_compressed(
            stream, embeddings=embeddings,
            sample_ids=np.array([row["sample_id"] for row in rows["train"]]),
            variant=np.array(selected),
        ),
        binary=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--variant", choices=("both", "noaugment", "augment"), default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=positive, default=50)
    parser.add_argument("--patience", type=positive, default=10)
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--accumulation", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--feature-workers", type=positive, default=4)
    parser.add_argument("--latency-samples", type=positive, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--amp", action="store_true")
    train(parse_model_args(parser, "cnn.yaml"))


if __name__ == "__main__":
    main()
