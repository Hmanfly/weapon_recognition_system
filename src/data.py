"""Audit and prepare the official PUBG course recording folders."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from .audio import decode_audio

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
OFFICIAL_FOLDERS = {"train": "gun_sound_train", "test": "gun_sound_test"}
FILENAME = re.compile(
    r"(?P<label>[a-z0-9]+)_(?P<distance>\d+m|None)_"
    r"(?P<direction>front|left|right|back|center|None)_(?P<sample_id>\d+)\.mp3",
    re.IGNORECASE,
)
META_COLUMNS = ("sample_id", "path", "label", "distance", "direction")
MANIFEST_COLUMNS = (
    *META_COLUMNS, "official_split", "sample_rate", "channels", "duration_s", "bytes",
    "file_sha256", "pcm_sha256", "weapon_name",
)
SPLIT_COLUMNS = (*META_COLUMNS, "official_split", "file_sha256", "pcm_sha256")
EXCEL_ALIASES = {"ak": "AKM", "m4": "M416", "m16": "M16A4", "kar": "98K"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def display_path(path):
    absolute = Path(os.path.abspath(path))
    return str(absolute.relative_to(ROOT)) if absolute.is_relative_to(ROOT) else str(absolute)


def parse_filename(name):
    match = FILENAME.fullmatch(name)
    if match is None:
        raise ValueError("命名应为 weapon_distance_direction_id.mp3")
    values = match.groupdict()
    values["label"] = values["label"].lower()
    for field in ("distance", "direction"):
        values[field] = "" if values[field].lower() == "none" else values[field].lower()
    if values["label"] == "nogun":
        if values["distance"] or values["direction"]:
            raise ValueError("nogun 背景录音不应有距离或方向标签")
    elif not values["distance"] or not values["direction"]:
        raise ValueError("武器录音缺少距离或方向标签")
    return values


def workbook_names(workbook_path):
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        records = iter(workbook.active.values)
        header = next(records)
        name_index = [str(value).strip().lower() for value in header].index("name")
        return [str(row[name_index]).strip() for row in records if row[name_index]]
    finally:
        workbook.close()


def weapon_mapping(labels, excel_names):
    names_by_case = {name.casefold(): name for name in excel_names}
    return {
        label: names_by_case.get(EXCEL_ALIASES.get(label, label).casefold()) if label != "nogun" else None
        for label in labels
    }


def scan_one(item):
    path, source = item
    row = {"path": display_path(path), "official_split": source}
    try:
        row.update(parse_filename(path.name))
        row["bytes"] = path.stat().st_size
        if row["bytes"] == 0:
            raise ValueError("空文件")
        row["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        samples, rate = decode_audio(path)
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
        digest = hashlib.sha256()
        digest.update(f"{rate}:{samples.shape[1]}:".encode("ascii"))
        digest.update(pcm.tobytes())
        row.update(
            sample_rate=rate, channels=samples.shape[1], duration_s=len(samples) / rate,
            pcm_sha256=digest.hexdigest(),
        )
    except (OSError, ValueError) as exc:
        row["error"] = str(exc)
    return row


def duplicates(rows, column):
    groups = defaultdict(list)
    for row in rows:
        groups[row[column]].append(row)
    return {key: group for key, group in groups.items() if len(group) > 1}


def choose_unique(rows):
    exclusions = {}
    for group in duplicates(rows, "sample_id").values():
        for row in group:
            exclusions[row["path"]] = "重复的原始样本编号"
    for group in duplicates(rows, "pcm_sha256").values():
        annotations = {(row["label"], row["distance"], row["direction"]) for row in group}
        if len(annotations) != 1:
            for row in group:
                exclusions[row["path"]] = "相同的音频内容有冲突标签"
            continue
        eligible = [row for row in group if row["path"] not in exclusions]
        eligible.sort(key=lambda row: (row["official_split"] != "test", row["sample_id"], row["path"]))
        for row in eligible[1:]:
            exclusions[row["path"]] = "与已保留样本的 PCM 内容一致"
    retained = [row for row in rows if row["path"] not in exclusions]
    excluded = [{**row, "error": exclusions[row["path"]]} for row in rows if row["path"] in exclusions]
    return retained, excluded


def split_rows(rows, seed, val_fraction):
    grouped = defaultdict(list)
    folds = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["official_split"] == "test":
            folds["test"].append(row)
        else:
            grouped[row["label"]].append(row)

    rng = random.Random(seed)
    for label, items in sorted(grouped.items()):
        rng.shuffle(items)
        n_val = min(len(items) - 1, max(1, round(len(items) * val_fraction))) if len(items) > 1 else 0
        folds["val"].extend(items[:n_val])
        folds["train"].extend(items[n_val:])
    for fold in folds.values():
        fold.sort(key=lambda row: (int(row["sample_id"]), row["path"]))
    for key in ("sample_id", "file_sha256", "pcm_sha256", "path"):
        if duplicates([row for fold in folds.values() for row in fold], key):
            raise RuntimeError(f"数据划分中出现重复字段 {key}")
    train_labels = {row["label"] for row in folds["train"]}
    non_train_labels = {row["label"] for part in ("test", "val") for row in folds[part]}
    if unknown := sorted(non_train_labels - train_labels):
        raise RuntimeError(f"验证或测试集包含官方训练来源没有的类别 {unknown}")
    if not all(folds.values()):
        raise RuntimeError("训练、验证和测试集都必须含有可用样本")
    return folds


def _counts(rows, field):
    counts = Counter(str(row[field]) or "未标注" for row in rows)
    return dict(sorted(counts.items()))


def _legacy_summary(legacy_path, source_rows):
    audit = {}
    file_specs = {"train": "train_selected_features(1).csv", "test": "test_selected_features.csv"}
    for split, name in file_specs.items():
        path = legacy_path / name
        if not path.is_file():
            continue
        records = read_csv(path)
        fields = ("weapon", "distance_label", "direction")
        def legacy_value(value):
            text = (value or "").strip().lower()
            return "" if text == "none" else text

        actual = Counter(tuple(legacy_value(row.get(key)) for key in fields) for row in records)
        expected = Counter(
            (row["label"], row["distance"], row["direction"])
            for row in source_rows if row["official_split"] == split
        )
        audit[split] = {
            "filename": name, "rows": len(records), "has_sample_id": bool(records) and "sample_id" in records[0],
            "matching_label_condition_counts": actual == expected,
            "condition_count_delta": sum((actual - expected).values()) + sum((expected - actual).values()),
        }
    return audit


def audit_and_split(raw_dir, excel_path, seed, val_fraction, workers):
    excel_names = workbook_names(excel_path)
    inputs = []
    for split, folder in OFFICIAL_FOLDERS.items():
        source = raw_dir / folder
        if not source.is_dir():
            raise FileNotFoundError(f"未找到原始课程目录 {source}")
        inputs.extend((file, split) for file in sorted(source.rglob("*"))
                      if file.is_file() and file.suffix.lower() == ".mp3")
    if not inputs:
        raise FileNotFoundError(f"在 {raw_dir} 未找到 MP3 数据")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inspected = list(pool.map(scan_one, inputs))
    rows = [row for row in inspected if "error" not in row]
    invalid = [row for row in inspected if "error" in row]
    retained, excluded = choose_unique(rows)
    folds = split_rows(retained, seed, val_fraction)

    labels = sorted({row["label"] for row in retained})
    mapping = weapon_mapping(labels, excel_names)
    for row in rows:
        row["weapon_name"] = mapping.get(row["label"])
    data = ROOT / "data"
    write_json(data / "mappings/weapon_mapping.json", mapping)
    write_json(data / "mappings/label_mapping.json", {
        "label_to_id": {label: i for i, label in enumerate(labels)},
        "id_to_label": dict(enumerate(labels)),
    })
    write_csv(data / "data_manifest.csv", rows, MANIFEST_COLUMNS)
    write_csv(data / "invalid_files.csv", invalid, ("path", "official_split", "error"))
    write_csv(data / "excluded_duplicates.csv", excluded, ("sample_id", "path", "official_split", "error"))
    for part, fold in folds.items():
        write_csv(data / f"splits/{part}.csv", fold, SPLIT_COLUMNS)
    write_json(ROOT / "configs/split_config.json", {
        "seed": seed, "target_validation_fraction_of_official_train": val_fraction,
        "official_test": OFFICIAL_FOLDERS["test"], "stratified_by": "label",
        "recording_group_field": None, "fingerprints_audited": ["file_sha256", "pcm_sha256"],
        "retained_counts": {name: len(fold) for name, fold in folds.items()},
    })

    durations = np.array([row["duration_s"] for row in rows])
    stats = {
        "files_scanned": len(inputs), "valid_decodes": len(rows), "invalid": len(invalid),
        "unique_retained": len(retained), "duplicates_excluded": len(excluded),
        "classification_labels": len(labels), "weapon_labels": len(labels) - ("nogun" in labels),
        "excel_weapon_rows": len(excel_names), "mapped_to_excel": sum(v is not None for v in mapping.values()),
        "weapon_labels_missing_excel": [k for k, v in mapping.items() if not v and k != "nogun"],
        "counts_by_original_folder": _counts(inspected, "official_split"),
        "class_counts": _counts(rows, "label"), "distance_counts": _counts(rows, "distance"),
        "direction_counts": _counts(rows, "direction"), "original_sampling_rates": _counts(rows, "sample_rate"),
        "original_channel_counts": _counts(rows, "channels"),
        "duration_seconds": dict(zip(("min", "p25", "median", "p75", "max"), np.quantile(
            durations, (0, 0.25, 0.5, 0.75, 1)
        ).tolist())),
        "duplicate_file_sha256_groups": len(duplicates(rows, "file_sha256")),
        "duplicate_pcm_sha256_groups": len(duplicates(rows, "pcm_sha256")),
        "duplicate_sample_id_groups": len(duplicates(rows, "sample_id")),
        "legacy_feature_tables": _legacy_summary(excel_path.parent, rows),
        "splits": {
            name: {"total": len(fold), "class_counts": _counts(fold, "label"),
                   "distance_counts": _counts(fold, "distance"), "direction_counts": _counts(fold, "direction")}
            for name, fold in folds.items()
        },
    }
    write_json(data / "data_audit.json", stats)
    _write_data_docs(stats)
    print(f"完成数据审计和划分：{len(inputs)} 份文件，{len(labels)} 类，"
          f"划分 {[len(fold) for fold in folds.values()]}，异常 {len(invalid)} 份。", flush=True)


def _write_data_docs(stats):
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    split_counts = "\n".join(f"| {name} | {data['total']} | {len(data['class_counts'])} |"
                             for name, data in stats["splits"].items())
    duration = stats["duration_seconds"]
    class_counts = stats["class_counts"]
    majors = sorted(class_counts, key=class_counts.get, reverse=True)[:3]
    major_count = sum(class_counts[label] for label in majors)
    major_text = "、".join(f"{label}（{class_counts[label]}）" for label in majors)
    legacy = "\n".join(
        f"- {name} 提供了 {entry['rows']} 行标签及特征，与官方音频分区的标签、距离、方向联合频数"
        f"{'一致' if entry['matching_label_condition_counts'] else '存在差异'}。"
        for name, entry in stats["legacy_feature_tables"].items()
    )
    audit_text = f"""# 课程音频数据审计

共扫描 {stats['files_scanned']} 份课程 MP3，有效解码 {stats['valid_decodes']} 份，异常 {stats['invalid']} 份。
分类包含 {stats['classification_labels']} 个类别，其中 {stats['weapon_labels']} 个武器标签和背景类 `nogun`。
最常见的三个类别为 {major_text}，合计占有效录音的 {major_count / stats['valid_decodes']:.1%}。
录音长度为 {duration['min']:.2f} 至 {duration['max']:.2f} 秒，中位数 {duration['median']:.2f} 秒。
原采样率与声道分布、距离与方向支持量见 `data/data_audit.json`。

| 分区 | 样本数 | 类别数 |
|---|---:|---:|
{split_counts}

初始武器 Excel 有 {stats['excel_weapon_rows']} 项，其中 {stats['mapped_to_excel']} 个条目可与课程类别对应。
其他武器类别可作为模型输出，其属性和库存状态取决于游戏资料库中的实际对应记录。

## 历史特征表

{legacy or '当前路径未附历史特征表。'}

历史表没有逐文件样本 ID，不能可靠连接到重新划分的验证集。实验从 MP3 重新提取特征，使用固定划分，并将历史表用于一致性审计。
"""
    (docs / "data_audit.md").write_text(audit_text, encoding="utf-8")
    leakage = f"""# 数据划分与泄漏检查

保留课程提供的官方测试分区。仅从官方训练分区按武器标签分层，以固定随机种子抽取验证样本，同一类别至少保留一份可用训练录音。具体比例、种子与实际数量见 `configs/split_config.json`。

已检查样本编号、路径、MP3 文件 SHA-256、原始采样率下按 16-bit 量化的逐声道 PCM SHA-256。全库检测结果分别为样本 ID 重复组 {stats['duplicate_sample_id_groups']}、文件哈希重复组 {stats['duplicate_file_sha256_groups']} 和解码内容重复组 {stats['duplicate_pcm_sha256_groups']}。排除 {stats['duplicates_excluded']} 份重复或冲突样本后，三个分区的这四个字段均互斥。

数据只给出武器、距离、方向、样本编号和官方分区。没有可独立核验的原始录音会话或侧录组 ID。哈希审计可检查精确重复，无法确证经裁切、移位或重新编码后的同源关系。编号相邻、条件一致不能作为真实会话 ID。

类别、距离、方向和样本编号为标签或审计字段。模型输入来自解码后的声学信号。预处理参数与超参数使用训练及验证分区确定。测试分区仅用于固定评估。
"""
    (docs / "data_leakage.md").write_text(leakage, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("all", "split", "features", "plots"), default="all")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "原始音频文件")
    parser.add_argument("--excel", type=Path, default=ROOT / "Arms.xlsx")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1 or not 1 <= args.workers <= 16:
        parser.error("验证比例需介于 0 和 1 之间，工作进程数需介于 1 和 16 之间。")
    if args.mode in {"all", "split"}:
        audit_and_split(args.raw_dir, args.excel, args.seed, args.val_fraction, args.workers)
    if args.mode in {"all", "features", "plots"}:
        from .prepare_features import extract, plot

        if args.mode in {"all", "features"}:
            extract(args.workers)
        if args.mode in {"all", "plots"}:
            plot()


if __name__ == "__main__":
    main()
