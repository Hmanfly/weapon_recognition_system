"""Frozen Microsoft BEATs encoder for 16 kHz course game audio."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.audio import CLIP_SAMPLES, FRAME, fit_length
from src.deep_learning.common import load_model

CHECKPOINT_NAME = "BEATs_iter3_plus_AS2M.pt"
CHECKPOINT_SHA256 = "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34"
UPSTREAM_REVISION = "732d834db70ee0fc3886b4bcbcfb4ce7fb829be2"


def verified_digest(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"BEATs 权重校验失败: {path}")
    return digest


def waveform_input(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # For sub-frame inputs, retain at least the first analysis frame as valid.
    retained = min(max(len(waveform), FRAME), CLIP_SAMPLES)
    return fit_length(waveform), np.arange(CLIP_SAMPLES) >= retained


def pool_tokens(tokens: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    valid = (~padding_mask).unsqueeze(-1)
    return (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


class BEATsEncoder(nn.Module):
    def __init__(self, checkpoint_path: Path):
        super().__init__()
        from vendor.beats.BEATs import BEATs, BEATsConfig

        self.checkpoint_sha256 = verified_digest(checkpoint_path)
        trained = load_model(checkpoint_path)
        config = BEATsConfig(trained["cfg"])
        if config.finetuned_model:
            raise ValueError("该项目需要 BEATs AS2M 自监督预训练编码器权重。")
        self.backbone = BEATs(config)
        self.backbone.load_state_dict(trained["model"])
        self.backbone.requires_grad_(False).eval()
        self.embedding_dim = config.encoder_embed_dim

    def forward(self, waveforms: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        tokens, mask = self.backbone.extract_features(waveforms, padding_mask=padding_mask)
        return pool_tokens(tokens, mask)

    def with_last_block_input(self, waveforms, padding_mask):
        """Retain the actual upstream last-block input alongside the frozen output."""
        captured = []

        def record(_module, args):
            captured.append(args[0].transpose(0, 1))

        final_block = self.backbone.encoder.layers[-1]
        hook = final_block.register_forward_pre_hook(record)
        try:
            tokens, mask = self.backbone.extract_features(waveforms, padding_mask=padding_mask)
        finally:
            hook.remove()
        return pool_tokens(tokens, mask), captured[0], mask
