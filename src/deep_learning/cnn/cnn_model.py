"""Three-block 2D CNN and the matching deployment predictor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.audio import log_mel
from src.deep_learning.common import load_model


class AudioCNN(nn.Module):
    def __init__(self, class_count: int):
        super().__init__()
        blocks = []
        for input_channels, output_channels in ((1, 16), (16, 32), (32, 64)):
            blocks.append(nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, class_count))

    def embedding(self, log_mels: torch.Tensor) -> torch.Tensor:
        return self.projection(self.pool(self.blocks(log_mels)))

    def forward(self, log_mels: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embedding(log_mels))


class CNNPredictor:
    def __init__(
        self, root: Path | str, variant: str | None = None, device: str | torch.device = "cpu",
    ):
        directory = Path(root) / "models" / "cnn"
        if variant in (None, "cnn"):
            with (directory / "selected.json").open(encoding="utf-8") as stream:
                variant = json.load(stream)["variant"]
        self.variant = variant.removeprefix("cnn_")
        if self.variant not in {"noaugment", "augment"}:
            raise ValueError(f"未知 CNN 方案: {variant}")
        self.device = torch.device(device)
        checkpoint = load_model(directory / f"cnn_{self.variant}.pth")
        self.labels = checkpoint["labels"]
        self.mean, self.std = checkpoint["input_mean"], checkpoint["input_std"]
        self.model = AudioCNN(len(self.labels))
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()

    def _inputs(self, waveform: np.ndarray) -> torch.Tensor:
        log_mels = (log_mel(waveform) - self.mean) / self.std
        return torch.from_numpy(log_mels[None, None, ...]).float().to(self.device)

    @torch.inference_mode()
    def predict_waveform(self, waveform: np.ndarray) -> tuple[str, float]:
        score, index = self.model(self._inputs(waveform)).softmax(dim=-1).max(dim=-1)
        return self.labels[int(index.item())], float(score.item())

    @torch.inference_mode()
    def embedding(self, waveform: np.ndarray) -> np.ndarray:
        return self.model.embedding(self._inputs(waveform))[0].cpu().numpy()

    @torch.inference_mode()
    def embeddings_from_log_mels(self, log_mels: torch.Tensor) -> np.ndarray:
        inputs = (log_mels.to(self.device) - self.mean) / self.std
        return self.model.embedding(inputs).cpu().numpy()
