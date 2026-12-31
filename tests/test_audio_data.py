from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio import AudioError, FRAME, SR, features, fit_length, load_audio, log_mel
from src.data import choose_unique, parse_filename, split_rows


def test_course_filename_metadata():
    assert parse_filename("ak_50m_right_0001.mp3") == {
        "label": "ak", "distance": "50m", "direction": "right", "sample_id": "0001",
    }
    assert parse_filename("nogun_None_None_0002.mp3")["distance"] == ""
    for name in ("anything.mp3", "ak_None_None_0003.mp3", "nogun_0m_center_0004.mp3"):
        with pytest.raises(ValueError):
            parse_filename(name)


def test_invalid_audio_is_reported(tmp_path):
    for name in ("invalid.mp3", "invalid.txt"):
        path = tmp_path / name
        path.write_text("no audio frames", encoding="utf-8")
        with pytest.raises(AudioError):
            load_audio(path)


def test_manual_feature_pipeline_preserves_amplitude_and_detects_tone(tmp_path):
    native_rate = 32_000
    clock = np.arange(native_rate) / native_rate
    tone = np.sin(2 * np.pi * 1000 * clock).astype(np.float32)
    stereo = np.column_stack((0.5 * tone, 0.25 * tone))
    path = tmp_path / "tone.wav"
    sf.write(path, stereo, native_rate, subtype="FLOAT")
    loaded = load_audio(path)
    assert loaded.shape == (SR,)
    metrics = features(loaded)
    assert metrics["rms_mean"] == pytest.approx(0.375 / 2 ** 0.5, abs=5e-4)
    assert metrics["spectral_centroid_mean"] == pytest.approx(1000, abs=6)
    assert metrics["spectral_rolloff_mean"] > 1000
    assert metrics["duration"] == pytest.approx(1.0)
    assert len([key for key in metrics if key.startswith("mfcc_")]) == 26
    assert np.isfinite(list(metrics.values())).all()
    assert log_mel(loaded).shape == (64, 298)
    assert np.isfinite(log_mel(loaded)).all()
    assert np.count_nonzero(fit_length(loaded)[SR:]) == 0
    assert features(np.zeros(FRAME), mfcc=False)["spectral_centroid_mean"] == 0


def test_official_mp3_if_present():
    path = Path(__file__).resolve().parents[1] / "原始音频文件/gun_sound_train/m24_200m_front_0097.mp3"
    if not path.is_file():
        pytest.skip("未安装原始课程录音目录")
    signal = load_audio(path)
    assert len(signal) > 3 * SR
    assert np.isfinite(signal).all() and np.any(signal)


def row(identifier, source, label="ak", pcm=None):
    return {
        "sample_id": f"{identifier:04d}", "official_split": source, "label": label,
        "distance": "0m", "direction": "center", "path": f"{source}/{identifier}.mp3",
        "file_sha256": f"file-{identifier}", "pcm_sha256": pcm or f"pcm-{identifier}",
    }


def test_duplicate_content_and_official_partition_preservation():
    original = [row(i, "train") for i in range(1, 7)]
    official_test = row(7, "test", pcm=original[0]["pcm_sha256"])
    conflict_a = row(8, "train", pcm="conflict")
    conflict_b = row(9, "train", label="m4", pcm="conflict")
    retained, excluded = choose_unique(original + [official_test, conflict_a, conflict_b])
    assert {item["sample_id"] for item in excluded} == {"0001", "0008", "0009"}
    folds = split_rows(retained, seed=2026, val_fraction=0.2)
    assert folds["test"] == [official_test]
    assert set(fold_row["official_split"] for fold_row in folds["val"]) == {"train"}
    assert folds == split_rows(retained, seed=2026, val_fraction=0.2)
    hashes = [item["pcm_sha256"] for fold in folds.values() for item in fold]
    assert len(hashes) == len(set(hashes))
