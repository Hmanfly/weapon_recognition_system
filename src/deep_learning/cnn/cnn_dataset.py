"""Deterministic log-Mel caching and independent training-only spectrogram masking."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import src.audio as audio
from src.deep_learning.common import atomic_write, cache_signature


def cached_log_mels(root: Path, rows_by_split: dict, workers: int) -> dict[str, torch.Tensor]:
    audio_source = hashlib.sha256(Path(audio.__file__).read_bytes()).hexdigest()
    signature = cache_signature(root, f"cnn-logmel-v1:{audio_source}")
    directory = root / "data" / "processed" / "cnn"
    result = {}

    def extract(path: str) -> np.ndarray:
        return audio.log_mel(audio.load_audio(root / path))

    for split, rows in rows_by_split.items():
        cache = directory / f"{split}_{signature}.npy"
        if cache.is_file():
            values = np.load(cache, allow_pickle=False)
        else:
            print(f"Log-Mel {split}: {len(rows)} files", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as workers_pool:
                vectors = workers_pool.map(extract, (row["path"] for row in rows))
                values = np.stack(list(vectors))[:, None, :, :].astype(np.float32)
            atomic_write(cache, lambda stream: np.save(stream, values, allow_pickle=False), binary=True)
        result[split] = torch.from_numpy(values)
    return result


def mask_time_frequency(batch: torch.Tensor) -> torch.Tensor:
    """Mask up to 18 time frames and six Mel bands per example."""
    augmented = batch.clone()
    sample_count, _, bands, frames = batch.shape
    # Construct all masks in one operation to avoid CUDA synchronization per example.
    for axis, size, maximum in ((2, bands, 6), (3, frames, 18)):
        widths = torch.randint(0, maximum + 1, (sample_count, 1), device=batch.device)
        starts = (torch.rand_like(widths, dtype=torch.float32) * (size - widths + 1)).long()
        positions = torch.arange(size, device=batch.device)
        mask = (positions >= starts) & (positions < starts + widths)
        mask = mask[:, None, :, None] if axis == 2 else mask[:, None, None, :]
        augmented.masked_fill_(mask, 0.0)
    return augmented
