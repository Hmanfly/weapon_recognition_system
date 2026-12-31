from pathlib import Path

import pytest

from main import resource_root


def test_desktop_bundle_and_explicit_override(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    assert resource_root(project, None) == project
    bundle = tmp_path / "bundle"
    (bundle / "models").mkdir(parents=True)
    (project / ".desktop-root").write_text("../bundle\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert resource_root(project, None) == bundle
    (project / "Arms.xlsx").touch()
    assert resource_root(project, Path("project")) == project


def test_typo_does_not_create_or_overwrite_database(tmp_path):
    bad = tmp_path / "bundle】"
    with pytest.raises(ValueError, match="不存在"):
        resource_root(tmp_path, bad)
    assert not bad.exists()
    db = bad / "storage/app.sqlite3"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="没有找到"):
        resource_root(tmp_path, bad)
    assert db.read_bytes() == b"preserve"
    assert resource_root(tmp_path, bad, custom_data=True) == bad
