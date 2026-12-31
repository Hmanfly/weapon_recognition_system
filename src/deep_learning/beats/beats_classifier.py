"""Lightweight transfer classifiers and deployment inference for BEATs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.deep_learning.beats.beats_encoder import (
    CHECKPOINT_NAME, BEATsEncoder, pool_tokens, waveform_input,
)
from src.deep_learning.common import load_model


class BEATsClassifier(nn.Module):
    def __init__(self, feature_dim: int, class_count: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, class_count),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.layers(embedding)


class LastBlockClassifier(nn.Module):
    """Unfreeze the final Transformer block, its predecessor trunk stays in eval mode."""

    def __init__(self, encoder: BEATsEncoder, head: BEATsClassifier):
        super().__init__()
        self.block = encoder.backbone.encoder.layers[-1]
        self.block.requires_grad_(True)
        if self.block.self_attn.has_relative_attention_bias:
            # This embedding is shared with all preceding frozen blocks.
            self.block.self_attn.relative_attention_bias.requires_grad_(False)
        transformer = encoder.backbone.encoder
        self.output_norm = transformer.layer_norm if transformer.layer_norm_first else nn.Identity()
        self.head = head

    def forward(self, prefix: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        # Position bias is recreated by the last block from the same shared embedding.
        tokens, _, _ = self.block(
            prefix.float().transpose(0, 1),
            self_attn_padding_mask=padding_mask,
            need_weights=False,
        )
        return self.head(pool_tokens(self.output_norm(tokens.transpose(0, 1)), padding_mask))


class FullBEATsClassifier(nn.Module):
    """A complete BEATs backbone and its course classification head."""

    def __init__(self, backbone, head: BEATsClassifier):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def encode(self, waveforms: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        tokens, mask = self.backbone.extract_features(waveforms, padding_mask=padding_mask)
        return pool_tokens(tokens, mask)

    def forward(self, waveforms: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(waveforms, padding_mask))


class BEATsPredictor:
    def __init__(
        self, root: Path | str, variant: str = "frozen", device: str | torch.device = "cpu",
    ):
        root = Path(root)
        self.variant = "frozen" if variant == "beats" else variant.removeprefix("beats_")
        if self.variant not in {"frozen", "partial", "full", "optimized"}:
            raise ValueError(f"未知 BEATs 方案: {variant}")
        directory = root / "models" / "beats"
        self.device = torch.device(device)
        checkpoint = load_model(directory / f"beats_{self.variant}.pth")
        self.labels = checkpoint["labels"]
        if self.variant in {"full", "optimized"}:
            from vendor.beats.BEATs import BEATs, BEATsConfig

            config = BEATsConfig(checkpoint["encoder_config"])
            head = BEATsClassifier(config.encoder_embed_dim, len(self.labels))
            model = FullBEATsClassifier(BEATs(config), head)
            model.load_state_dict(checkpoint["model"])
            model.requires_grad_(False).to(self.device).eval()
            self.head = model.head
            self.encode = model.encode
            return
        self.encoder = BEATsEncoder(directory / CHECKPOINT_NAME)
        self.head = BEATsClassifier(self.encoder.embedding_dim, len(self.labels))
        if self.variant == "partial":
            tail = LastBlockClassifier(self.encoder, self.head)
            tail.load_state_dict(checkpoint["model"])
        else:
            self.head.load_state_dict(checkpoint["model"])
        self.encoder.requires_grad_(False).to(self.device).eval()
        self.head.requires_grad_(False).to(self.device).eval()
        self.encode = self.encoder

    def _embedding(self, waveform: np.ndarray) -> torch.Tensor:
        waveform, mask = waveform_input(waveform)
        return self.encode(
            torch.from_numpy(waveform[None, ...]).to(self.device),
            torch.from_numpy(mask[None, ...]).to(self.device),
        )

    @torch.inference_mode()
    def predict_waveform(self, waveform: np.ndarray) -> tuple[str, float]:
        score, index = self.head(self._embedding(waveform)).softmax(dim=-1).max(dim=-1)
        return self.labels[int(index.item())], float(score.item())

    @torch.inference_mode()
    def embedding(self, waveform: np.ndarray) -> np.ndarray:
        return self._embedding(waveform)[0].cpu().numpy()
