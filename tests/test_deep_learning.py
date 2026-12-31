from pathlib import Path

import numpy as np
import pytest
import torch

from src.audio import CLIP_SAMPLES, FRAME, log_mel
from src.deep_learning.beats.beats_classifier import BEATsClassifier, LastBlockClassifier
from src.deep_learning.beats.beats_encoder import CHECKPOINT_NAME, BEATsEncoder, pool_tokens, waveform_input
from src.deep_learning.cnn.cnn_dataset import mask_time_frequency
from src.deep_learning.cnn.cnn_model import AudioCNN


def test_cnn_shapes_and_training_transform():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    data = np.linspace(-0.1, 0.1, CLIP_SAMPLES, dtype=np.float32)
    mel = log_mel(data)
    batch = torch.ones(4, 1, *mel.shape)
    masked = mask_time_frequency(batch)
    assert torch.equal(batch, torch.ones_like(batch))
    assert masked.shape == batch.shape
    assert masked.eq(0).any() and masked.eq(1).any()
    model = AudioCNN(38).eval()
    with torch.inference_mode():
        assert model(masked).shape == (4, 38)
        assert model.embedding(masked).shape == (4, 128)


def test_beats_input_mask_and_padding_pool():
    data = np.ones(24, dtype=np.float32)
    waveform, mask = waveform_input(data)
    assert waveform.shape == mask.shape == (CLIP_SAMPLES,)
    assert waveform[:24].sum() == 24
    assert np.count_nonzero(waveform[24:]) == 0
    assert mask[:FRAME].sum() == 0 and mask[FRAME:].all()
    vectors = torch.tensor([[[1.0, 3.0], [3.0, 9.0], [100.0, 200.0]]])
    padding = torch.tensor([[False, False, True]])
    torch.testing.assert_close(pool_tokens(vectors, padding), torch.tensor([[2.0, 6.0]]))


def test_beats_partial_replay_matches_full_encoder():
    path = Path(__file__).resolve().parents[1] / "models" / "beats" / CHECKPOINT_NAME
    if not path.is_file():
        pytest.skip("课程 BEATs 预训练权重尚未放置")
    torch.set_num_threads(2)
    encoder = BEATsEncoder(path).eval()
    head = BEATsClassifier(encoder.embedding_dim, 3).eval()
    tail = LastBlockClassifier(encoder, head).eval()
    signal = np.sin(np.arange(8_000, dtype=np.float32) * 0.12) * 0.01
    waveform, mask = waveform_input(signal)
    with torch.inference_mode():
        pooled, prefix, padding = encoder.with_last_block_input(
            torch.from_numpy(waveform[None]), torch.from_numpy(mask[None]),
        )
        torch.testing.assert_close(head(pooled), tail(prefix, padding), rtol=3e-5, atol=3e-6)
    assert any(param.requires_grad for param in tail.block.parameters())
    assert all(not param.requires_grad for param in encoder.backbone.encoder.layers[0].parameters())
