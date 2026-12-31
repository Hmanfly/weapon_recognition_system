"""Private release setup should be repeatable and preserve locally trained models."""
import hashlib
from zipfile import ZipFile

import pytest

from scripts.restore_resources import digest, missing_files, restore_asset


def test_offline_restore_only_installs_verified_members(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    name = "models.zip"
    model = "models/cnn/cnn_best.pth"
    blob = b"test-only model data"
    files = {model: hashlib.sha256(blob).hexdigest()}
    with ZipFile(tmp_path / name, "w") as archive:
        archive.writestr(model, blob)
        archive.writestr("../other", b"not listed")
    spec = {"sha256": digest(tmp_path / name), "bytes": (tmp_path / name).stat().st_size,
            "files": files}
    restore_asset(root, name, spec, missing_files(root, files), {}, tmp_path)
    assert (root / model).read_bytes() == blob
    assert not (tmp_path / "other").exists()
    assert not missing_files(root, files)
    (root / model).write_bytes(b"fine-tuned")
    with pytest.raises(ValueError, match="已保留"):
        missing_files(root, files)
    assert (root / model).read_bytes() == b"fine-tuned"


def test_failed_integrity_check_leaves_no_checkpoint(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    source = tmp_path / "model.pth"
    source.write_bytes(b"bad")
    spec = {"path": "models/model.pth", "bytes": 3, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="校验失败"):
        restore_asset(root, source.name, spec, {spec["path"]: spec["sha256"]}, {}, tmp_path)
    assert list(root.iterdir()) == []


def test_disallow_paths_outside_project(tmp_path):
    with pytest.raises(ValueError, match="超出工程目录"):
        missing_files(tmp_path, {"../model.pth": "0" * 64})
