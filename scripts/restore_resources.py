"""Restore a pinned private release without replacing existing models or recordings."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def asset_files(root, name, spec):
    if name == "recordings.zip":
        with (root / "data/data_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            return {row["path"]: row["file_sha256"] for row in csv.DictReader(f)}
    if "path" in spec:
        return {spec["path"]: spec["sha256"]}
    return spec["files"]


def missing_files(root, files):
    missing = {}
    for relative, expected in files.items():
        target = root / relative
        if not target.resolve().is_relative_to(root) or ".." in Path(relative).parts:
            raise ValueError(f"资源路径超出工程目录，已停止：{relative}")
        if target.exists() or target.is_symlink():
            if not target.is_file() or digest(target) != expected:
                raise ValueError(f"已有文件与发布版不同，已保留。若要恢复，请先移走：{target}")
        else:
            missing[relative] = expected
    return missing


def restore_asset(root, name, spec, missing, release, offline):
    with TemporaryDirectory(prefix=".resources-", dir=root) as scratch:
        temp = Path(scratch)
        if offline is None:
            print(f"正在下载 {name}（{spec['bytes'] / 1e6:.1f} MB）", flush=True)
            subprocess.run(["gh", "release", "download", release["tag"],
                            "--repo", release["repository"], "--pattern", name,
                            "--dir", str(temp)], check=True)
        source = (offline or temp) / name
        if source.stat().st_size != spec["bytes"] or digest(source) != spec["sha256"]:
            raise ValueError(f"发布文件校验失败：{name}")
        # Only copy manifest entries. Never extract arbitrary paths from the archive.
        staged = {}
        if "path" in spec:
            item = source
            if offline is not None:
                item = temp / name
                shutil.copyfile(source, item)
            staged[spec["path"]] = item
        else:
            with ZipFile(source) as archive:
                for index, (relative, expected) in enumerate(missing.items()):
                    item = temp / str(index)
                    with archive.open(relative) as src, item.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    if digest(item) != expected:
                        raise ValueError(f"解压文件校验失败：{relative}")
                    staged[relative] = item
        for relative, item in staged.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Both paths are on the same filesystem. A concurrent writer wins safely.
            os.link(item, target)
        print(f"{name} 已恢复 {len(staged)} 个文件。", flush=True)


def render_matrices(root):
    sys.path.insert(0, str(root))
    import pandas as pd
    from src.evaluation.metrics import plot_matrix

    for source in sorted((root / "results/confusion_matrices").glob("*.csv")):
        output = source.with_suffix(".png")
        if output.exists() and output.stat().st_mtime >= source.stat().st_mtime:
            continue
        table = pd.read_csv(source, index_col=0)
        if list(table.index) != list(table.columns):
            raise ValueError(f"混淆矩阵标签顺序不一致：{source}")
        plot_matrix(table.to_numpy(), list(table.index), output)


def main():
    parser = argparse.ArgumentParser(description="恢复项目模型和课程录音，生成本地混淆矩阵图。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-dir", type=Path, help="使用已下载的 Release 附件所在目录")
    mode.add_argument("--check", action="store_true", help="只核对模型和录音，不下载或写入文件")
    args = parser.parse_args()
    release = json.loads((ROOT / "configs/resources.json").read_text(encoding="utf-8"))
    pending = {}
    total = 0
    for name, spec in release["assets"].items():
        files = asset_files(ROOT, name, spec)
        total += len(files)
        pending[name] = missing_files(ROOT, files)
    count = sum(map(len, pending.values()))
    if args.check and count:
        raise ValueError(f"缺少 {count} 个文件，请运行 python scripts/restore_resources.py 恢复。")
    if count and not args.from_dir and not shutil.which("gh"):
        raise ValueError("请先安装 GitHub CLI 并运行 gh auth login，或用 --from-dir 指定附件目录。")
    for name, missing in pending.items():
        if missing:
            restore_asset(ROOT, name, release["assets"][name], missing, release, args.from_dir)
    print(f"{total} 个模型相关文件及录音通过 SHA-256 校验。")
    if not args.check:
        render_matrices(ROOT)
        print("运行资源已就绪，可运行 python main.py。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"资源恢复未完成：{exc}")
