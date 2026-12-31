import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from src.evaluation.metrics import load_split
from src.retrieval.similarity_search import SimilarityIndex, content_sha256
from src.services.prediction_service import MODEL_ARTIFACTS, PredictionService

ROOT = Path(__file__).resolve().parents[1]
NEED_ARTIFACTS = pytest.mark.skipif(
    os.environ.get("COURSE_ARTIFACTS") != "1", reason="set COURSE_ARTIFACTS=1 after training"
)


@NEED_ARTIFACTS
def test_fixed_course_splits_and_fingerprints():
    splits = {name: load_split(ROOT, name) for name in ("train", "val", "test")}
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 2195
    assert (splits["test"]["official_split"] == "test").all()
    assert all((splits[name]["official_split"] == "train").all() for name in ("train", "val"))
    assert all(frame["label"].nunique() == 38 for frame in splits.values())
    for key in ("sample_id", "path", "file_sha256", "pcm_sha256"):
        sets = [set(frame[key]) for frame in splits.values()]
        assert sum(map(len, sets)) == len(set.union(*sets))


@NEED_ARTIFACTS
def test_inference_loads_every_model(tmp_path):
    import torch

    torch.set_num_threads(2)
    test = load_split(ROOT, "test")
    labels = set(test["label"])
    audio = ROOT / test[test["label"] == "m4"].iloc[0]["path"]
    service = PredictionService(ROOT)
    standalone = ROOT / MODEL_ARTIFACTS["beats_full"]
    expected_models = set(MODEL_ARTIFACTS)
    for optional in ("beats_full", "beats_optimized"):
        if not (ROOT / MODEL_ARTIFACTS[optional]).is_file():
            expected_models.remove(optional)
    assert expected_models <= set(service.available_models())
    for model in expected_models:
        result = service.predict(audio, model, top_k=0)
        assert result["label"] in labels
        assert math.isfinite(result["score"]) and result["score_type"]
        if result["label"] != "nogun":
            assert result["distance"] in set(test["distance"])
            assert math.isfinite(result["distance_score"])

    if standalone.is_file():
        checkpoint = tmp_path / MODEL_ARTIFACTS["beats_full"]
        checkpoint.parent.mkdir(parents=True)
        checkpoint.symlink_to(standalone)
        offline = PredictionService(tmp_path)
        assert offline.available_models() == ["beats_full"]
        assert offline.predict(audio, "beats_full", top_k=0)["label"] in labels

    renamed = tmp_path / "misleading_600m_front_0000.mp3"
    shutil.copyfile(audio, renamed)
    assert service.predict(audio, "svm", top_k=0) == service.predict(renamed, "svm", top_k=0)
    background = ROOT / test[test["label"] == "nogun"].iloc[0]["path"]
    assert service.predict(background, "knn", top_k=0)["label"] in labels


@NEED_ARTIFACTS
def test_retrieval_uses_training_audio_and_excludes_self(tmp_path):
    train = load_split(ROOT, "train")
    path = ROOT / train.iloc[0]["path"]
    copy = tmp_path / "same-audio.mp3"
    shutil.copyfile(path, copy)
    service = PredictionService(ROOT)
    output = service.predict(copy, "cnn", top_k=5)
    training_paths = set(train["path"])
    neighbors = output["similar"]
    assert len(neighbors) == 5
    assert all(row["path"] in training_paths for row in neighbors)
    assert all(content_sha256(ROOT / row["path"]) != content_sha256(copy) for row in neighbors)
    assert [item["similarity"] for item in neighbors] == sorted(
        (item["similarity"] for item in neighbors), reverse=True
    )
    assert SimilarityIndex(ROOT / "storage" / "embedding_index.npz").metadata.shape[0] == len(train)


@NEED_ARTIFACTS
def test_actionable_audio_and_missing_model_errors(tmp_path):
    path = ROOT / load_split(ROOT, "test").iloc[0]["path"]
    service = PredictionService(ROOT)
    with pytest.raises(FileNotFoundError, match="不存在"):
        service.predict(tmp_path / "missing.mp3", "knn")
    non_audio = tmp_path / "notes.txt"
    non_audio.write_text("not an audio file")
    with pytest.raises(ValueError, match="MP3"):
        service.predict(non_audio, "knn")
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"invalid mp3")
    with pytest.raises(ValueError):
        service.predict(broken, "knn")
    with pytest.raises(FileNotFoundError, match="缺少权重"):
        PredictionService(tmp_path).predict(path, "knn")


def test_cuda_error_and_cpu_fallback():
    source = (
        "from src.deep_learning.common import resolve_device\n"
        "assert resolve_device('auto').type == 'cpu'\n"
        "try:\n resolve_device('cuda')\n"
        "except RuntimeError as error:\n assert 'CUDA' in str(error)\n"
        "else:\n raise AssertionError('expected missing GPU error')\n"
    )
    subprocess.run(
        [sys.executable, "-c", source], cwd=ROOT, check=True, timeout=45,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
