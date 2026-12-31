"""Split loading, reproducible PyTorch training and comparable experiment exports."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SPLITS = ("train", "val", "test")
PREDICTION_COLUMNS = ("sample_id", "path", "label", "prediction", "score", "distance", "direction")


def read_split(root: Path, name: str) -> list[dict[str, str]]:
    path = root / "data" / "splits" / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"数据划分为空: {path}")
    ids = {row["sample_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError(f"数据划分含重复 sample_id: {path}")
    return rows


def cache_signature(root: Path, preprocessing: str) -> str:
    digest = hashlib.sha256(preprocessing.encode())
    for split in SPLITS:
        digest.update((root / "data" / "splits" / f"{split}.csv").read_bytes())
    return digest.hexdigest()[:20]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
        if name == "cpu":
            print("CUDA 当前不可用，使用 CPU。", flush=True)
    device = torch.device(name)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()
    ):
        raise RuntimeError("所选 CUDA 设备不可用。可通过 --device cpu 运行。")
    return device


def configure(seed: int, threads: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Requiring determinism where available preserves GPU support for otherwise unsupported operators.
    torch.use_deterministic_algorithms(True, warn_only=True)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def process_peak_rss() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == "darwin" else usage * 1024


def resources(device: torch.device) -> dict:
    cuda = device.type == "cuda"
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if cuda else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory if cuda else None,
        "visible_gpu_count": torch.cuda.device_count(),
        "used_gpu_count": int(cuda),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else 0,
        "peak_process_rss_bytes": process_peak_rss(),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
    }


def atomic_write(path: Path, writer, *, binary: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as output:
        temporary = Path(output.name)
        try:
            with output:
                writer(output)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_model(path: Path, checkpoint: dict) -> None:
    atomic_write(path, lambda stream: torch.save(checkpoint, stream), binary=True)


def load_model(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(path: Path, data: dict) -> None:
    atomic_write(path, lambda stream: json.dump(data, stream, ensure_ascii=False, indent=2))


def write_rows(path: Path, columns, rows) -> None:
    def write(stream):
        output = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        output.writeheader()
        output.writerows(rows)

    atomic_write(path, write)


def write_predictions(root: Path, name: str, rows, labels, ids, scores) -> None:
    records = [
        {**row, "prediction": labels[int(index)], "score": f"{float(score):.8f}"}
        for row, index, score in zip(rows, ids, scores, strict=True)
    ]
    write_rows(root / "results" / "predictions" / f"{name}.csv", PREDICTION_COLUMNS, records)


def class_ids(rows, labels) -> torch.Tensor:
    indices = {label: index for index, label in enumerate(labels)}
    return torch.tensor([indices[row["label"]] for row in rows], dtype=torch.long)


def loader(values, targets, batch_size: int, device: torch.device, seed: int | None = None) -> DataLoader:
    return DataLoader(
        TensorDataset(*values, targets),
        batch_size=batch_size,
        shuffle=seed is not None,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def evaluate(model, batches, device, class_count) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    actual, predicted, scores = [], [], []
    total_loss = 0.0
    for *values, targets in batches:
        logits = model(*(value.to(device, non_blocking=True) for value in values))
        targets = targets.to(device, non_blocking=True)
        total_loss += criterion(logits, targets).item()
        score, index = logits.float().softmax(dim=-1).max(dim=-1)
        actual.extend(targets.cpu().tolist())
        predicted.extend(index.cpu().tolist())
        scores.extend(score.cpu().tolist())
    return {
        "loss": total_loss / len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=range(class_count), average="macro", zero_division=0)),
        "predicted": predicted,
        "scores": scores,
    }


def fit(
    model, train_batches, val_batches, device, class_count, optimizer, *,
    epochs, patience, amp=False, augment=None, accumulation=1, clip_grad=None,
) -> tuple[dict, list[dict], float]:
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    precision = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    best_score, best_state, waiting = (-1.0, float("-inf")), None, 0
    curve = []
    sync(device)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_samples = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (*values, targets) in enumerate(train_batches, start=1):
            values = [value.to(device, non_blocking=True) for value in values]
            targets = targets.to(device, non_blocking=True)
            if augment:
                values[0] = augment(values[0])
            with torch.autocast(device_type=device.type, enabled=amp, dtype=precision):
                loss = criterion(model(*values), targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"第 {epoch} 轮出现非有限损失。")
            group_start = ((step - 1) // accumulation) * accumulation
            group_size = min(accumulation, len(train_batches) - group_start)
            scaler.scale(loss / group_size).backward()
            if step % accumulation == 0 or step == len(train_batches):
                if clip_grad:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        (param for param in model.parameters() if param.requires_grad), clip_grad,
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(targets)
            total_samples += len(targets)
        metrics = evaluate(model, val_batches, device, class_count)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_samples,
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        curve.append(record)
        print(
            f"epoch {epoch}/{epochs} train_loss={record['train_loss']:.4f} "
            f"val_loss={record['val_loss']:.4f} val_macro_f1={record['val_macro_f1']:.4f}",
            flush=True,
        )
        score = (metrics["macro_f1"], -metrics["loss"])
        if score > best_score:
            best_score, waiting = score, 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            waiting += 1
            if waiting >= patience:
                break
    sync(device)
    return best_state, curve, time.perf_counter() - started


def output_curve(root: Path, section: str, name: str, curve: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory = root / "results" / section
    write_rows(directory / f"{name}_curve.csv", list(curve[0]), curve)
    figure = Figure(figsize=(8, 3.3), layout="constrained")
    FigureCanvasAgg(figure)
    loss_chart, f1_chart = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in curve]
    for key, label in [("train_loss", "Train"), ("val_loss", "Validation")]:
        loss_chart.plot(epochs, [row[key] for row in curve], label=label)
    loss_chart.legend()
    loss_chart.set(xlabel="Epoch", ylabel="Cross-entropy")
    f1_chart.plot(epochs, [row["val_macro_f1"] for row in curve], color="#0c866b")
    f1_chart.set(xlabel="Epoch", ylabel="Validation Macro F1", ylim=(0, 1.02))
    figure.savefig(directory / f"{name}_curve.png", dpi=150)


def best_epoch(curve: list[dict]) -> dict:
    return max(curve, key=lambda row: (row["val_macro_f1"], -row["val_loss"]))


def measure_latency(predict, waveforms, device) -> dict[str, float | int]:
    predict(waveforms[0])
    sync(device)
    timings = []
    for waveform in waveforms:
        started = time.perf_counter()
        predict(waveform)
        sync(device)
        timings.append(1000 * (time.perf_counter() - started))
    return {
        "inference_ms_per_sample": float(np.mean(timings)),
        "inference_p95_ms": float(np.percentile(timings, 95)),
        "inference_latency_samples": len(timings),
    }


def positive(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise ValueError("参数需为正整数。")
    return integer



def parse_model_args(parser, config_filename: str):
    """Use the project YAML defaults while retaining explicit CLI overrides."""
    preliminary, _ = parser.parse_known_args()
    config_path = preliminary.root / "configs" / config_filename
    if config_path.is_file():
        import yaml

        with config_path.open(encoding="utf-8") as stream:
            defaults = yaml.safe_load(stream) or {}
        parser.set_defaults(**defaults)
    return parser.parse_args()
