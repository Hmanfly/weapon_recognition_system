"""Export handcrafted features and reproducible figures from the fixed manifests."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .audio import (
    HOP, SR, features, librosa_reference, load_audio, mfcc_matrix, waveform_spectrum,
)
from .data import META_COLUMNS, ROOT, read_csv, write_csv, write_json


def split_records():
    return {
        name: read_csv(ROOT / f"data/splits/{name}.csv")
        for name in ("train", "val", "test")
    }


def feature_record(row):
    path = ROOT / row["path"]
    return {**{key: row[key] for key in META_COLUMNS}, **features(load_audio(path))}


def extract(workers):
    rows = [row for fold in split_records().values() for row in fold]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        recorded = list(pool.map(feature_record, rows))
    if not recorded:
        raise ValueError("固定划分无样本，无法提取特征")
    enhanced = tuple(recorded[0])
    basic = tuple(key for key in enhanced if not key.startswith("mfcc_"))
    output = ROOT / "data/features"
    write_csv(output / "basic_features.csv", recorded, basic)
    write_csv(output / "enhanced_features.csv", recorded, enhanced)
    print(f"导出 {len(recorded)} 行声学特征，基础 {len(basic) - len(META_COLUMNS)} 列，"
          f"含 MFCC {len(enhanced) - len(META_COLUMNS)} 列。", flush=True)


def save_figure(fig, folder, name):
    import matplotlib.pyplot as plt

    path = ROOT / "figures" / folder
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _population_plots(plt, stats):
    class_counts = stats["class_counts"]
    labels = sorted(class_counts, key=class_counts.get, reverse=True)
    fig, axis = plt.subplots(figsize=(11, 8))
    labels.reverse()
    axis.barh(labels, [class_counts[label] for label in labels], color="#246d86")
    axis.set(xlabel="Course audio clips", title="Class frequency")
    axis.grid(axis="x", alpha=0.2)
    save_figure(fig, "data_distribution", "class_frequency")

    conditions = (
        ("distance_counts", "Game distance label", ("0m", "50m", "100m", "200m", "400m", "600m")),
        ("direction_counts", "Game direction label", ("center", "front", "back", "left", "right")),
    )
    fig, axes = plt.subplots(ncols=2, figsize=(10, 3.8))
    for axis, (key, subject, ordered) in zip(axes, conditions):
        counts = stats[key]
        labels = [label for label in ordered if label in counts]
        unlabeled = counts.get("未标注", 0)
        values = [counts[label] for label in labels]
        if unlabeled:
            labels.append("unlabeled")
            values.append(unlabeled)
        axis.bar(labels, values, color="#246d86")
        axis.set(xlabel=subject, ylabel="Course audio clips")
        axis.tick_params(axis="x", labelrotation=20)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "data_distribution", "recording_conditions")


def _examples(train):
    examples = []
    for label, distance, direction in (
        ("ak", "0m", "center"), ("m24", "0m", "center"),
        ("ak", "400m", "front"), ("nogun", "", ""),
    ):
        sample = next((r for r in train if (r["label"], r["distance"], r["direction"]) ==
                       (label, distance, direction)), None)
        if sample:
            examples.append((sample, load_audio(ROOT / sample["path"])))
    return examples or [(train[0], load_audio(ROOT / train[0]["path"]))]


def _signal_plots(plt, examples):
    n_examples = len(examples)
    settings = (("waveforms", "Amplitude", "Time (s)"), ("spectra", "Magnitude (dB)", "Frequency (Hz)"))
    spectra = [waveform_spectrum(signal) for _, signal in examples]
    for column, (folder, ylabel, xlabel) in enumerate(settings):
        fig, axes = plt.subplots(nrows=n_examples, figsize=(10, 2.0 * n_examples), squeeze=False)
        for axis, ((row, _), curves) in zip(axes[:, 0], zip(examples, spectra)):
            x, y = curves[2 * column:2 * column + 2]
            axis.plot(x, y, color="#266b83", linewidth=0.55)
            axis.set(title=Path(row["path"]).name, ylabel=ylabel)
            if column == 0:
                axis.set_ylim(-1, 1)
            else:
                axis.set_ylim(-115, 0)
            axis.grid(alpha=0.18)
        axes[-1, 0].set_xlabel(xlabel)
        fig.tight_layout()
        save_figure(fig, folder, "representative_examples")

    fig, axes = plt.subplots(nrows=n_examples, figsize=(10, 2.3 * n_examples), squeeze=False)
    for axis, (row, signal) in zip(axes[:, 0], examples):
        mfcc = mfcc_matrix(signal)
        artist = axis.imshow(mfcc[1:], cmap="RdBu_r", aspect="auto", origin="lower",
                             vmin=-80, vmax=80,
                             extent=(0, mfcc.shape[1] * HOP / SR, 1.5, mfcc.shape[0] + 0.5))
        axis.set(title=Path(row["path"]).name, ylabel="MFCC index")
        axis.set_yticks((2, 5, 8, 11, 13))
        fig.colorbar(artist, ax=axis, pad=0.012)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    save_figure(fig, "mfcc", "representative_examples")


def _condition_plots(plt, train_features, examples):
    by_group = {
        label: [row for row in train_features if row["label"] == label and row["distance"] == "0m"]
        for label in ("ak", "m4", "m24")
    }
    by_group = {key: rows for key, rows in by_group.items() if rows}
    if len(by_group) < 2:
        return
    fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(9.5, 6))
    fields = (
        ("rms_mean", "Mean frame RMS"), ("zcr_mean", "Mean frame ZCR"),
        ("spectral_centroid_mean", "Mean spectral centroid (Hz)"),
        ("spectral_rolloff_mean", "Mean spectral rolloff (Hz)"),
    )
    for axis, (feature, title) in zip(axes.flat, fields):
        axis.boxplot([[float(row[feature]) for row in rows] for rows in by_group.values()],
                     patch_artist=True, boxprops={"facecolor": "#c6e3eb"},
                     medianprops={"color": "#155568"}, widths=0.52)
        axis.set_xticks(range(1, len(by_group) + 1), [f"{key}\n(n={len(rows)})" for key, rows in by_group.items()])
        axis.set(ylabel=title)
        axis.grid(axis="y", alpha=0.22)
    fig.suptitle("Training clips · 0m center conditions")
    fig.tight_layout()
    save_figure(fig, "features", "training_feature_distributions")

    reference_rows = []
    references = {}
    for row, signal in examples:
        reference_rows.append({
            **{key: row[key] for key in META_COLUMNS}, **features(signal, mfcc=False),
        })
        references[row["sample_id"]] = librosa_reference(signal)
    output = ROOT / "data/features"
    write_csv(output / "representative_features.csv", reference_rows, tuple(reference_rows[0]))
    write_json(output / "librosa_reference.json", references)

    medians = [
        {"label": label, "n": len(rows), **{
            field: float(np.median([float(row[field]) for row in rows])) for field, _ in fields
        }}
        for label, rows in by_group.items()
    ]
    write_csv(output / "training_condition_medians.csv", medians, tuple(medians[0]))
    _write_acoustic_notes(reference_rows, references, medians)


def _write_acoustic_notes(examples, references, medians):
    rows = "\n".join(
        f"| {Path(row['path']).name} | {row['rms_mean']:.4f} | {row['peak_mean']:.4f} |"
        f" {row['spectral_centroid_mean']:.1f} | {row['spectral_rolloff_mean']:.1f} |"
        for row in examples
    )
    rms_error = max(x["rms_max_abs_error"] for x in references.values())
    centroid_error = max(x["spectral_centroid_max_abs_error_hz"] for x in references.values())
    medians_text = "、".join(
        f"{row['label']}（n={row['n']}，RMS {row['rms_mean']:.4f}，"
        f"谱心 {row['spectral_centroid_mean']:.1f} Hz）" for row in medians
    )
    most_loud = Path(max(examples, key=lambda row: row["rms_mean"])["path"]).name
    least_loud = Path(min(examples, key=lambda row: row["rms_mean"])["path"]).name
    high_centroid = Path(max(examples, key=lambda row: row["spectral_centroid_mean"])["path"]).name
    low_centroid = Path(min(examples, key=lambda row: row["spectral_centroid_mean"])["path"]).name
    amplitude_text = f"""示例图使用统一的振幅和幅度谱纵轴。{most_loud} 的帧 RMS 均值最高，{least_loud} 最低。时域图可用于对照录音内的强冲击时刻与安静区域。
{high_centroid} 的帧谱心均值最高，{low_centroid} 最低，反映这几份录音在频谱幅值重心上的差异。单个样本的波形和频谱用于示例，类别规律以同条件分布与固定测试评估为依据。"""
    (ROOT / "docs/audio_features.md").write_text(f"""# 声学处理与图表

音频解码后等权平均各声道，用多相抗混叠滤波重采样至 16 kHz。传统声学统计保持完整音频和相对幅度。分析帧为 25 ms、帧移 10 ms；FFT 使用 Hann 窗和 512 点。

- RMS = √(Σx[n]² / N)，反映帧级能量。
- ZCR = 相邻采样点符号变化次数 / N。峰值为 max(|x[n]|)。
- 令 A[k] = |FFT(x·Hann)[k]|，p[k] = A[k] / ΣA[k]。谱心为 Σf[k]p[k]，谱带宽为 √(Σ(f[k] − 谱心)²p[k])。
- 谱滚降频率取累计谱幅值首次到达 85% 时的频率。纯静音帧的三个谱量均为 0。
- 每个帧级指标取均值和总体标准差。MFCC 以 64 个 Mel 三角滤波器计算功率，经对数压缩和正交 DCT-II，保留前 13 个系数并分别统计均值和总体标准差。
- CNN 固定使用 3 秒。长录音选取能覆盖最大短时能量帧的窗口，短录音右补零。基准为固定幅度范围的 64 维 Log-Mel，并沿用训练、测试和 GUI 的同一实现。BEATs 使用官方滤波组与预训练编码器，详见其独立说明。

NumPy 实现与 Librosa 统一分析帧和频谱输入后，示例录音 RMS 最大绝对误差为 {rms_error:.3g}，谱心最大绝对误差为 {centroid_error:.3g} Hz。

## 录音对照

| 录音 | 平均 RMS | 平均峰值 | 平均谱心 / Hz | 平均谱滚降 / Hz |
|---|---:|---:|---:|---:|
{rows}

{amplitude_text}
在同为标注 0m 的课程训练录音中，各分布中位数为 {medians_text}。

图表见 `figures/waveforms`、`figures/spectra`、`figures/features` 与 `figures/mfcc`。MFCC 图绘制第 2 至 13 个系数以便观察时间结构，数据表保留全部 13 个系数。
""", encoding="utf-8")


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False, "axes.spines.top": False})
    with (ROOT / "data/data_audit.json").open(encoding="utf-8") as stream:
        stats = json.load(stream)
    folds = split_records()
    train_ids = {row["sample_id"] for row in folds["train"]}
    train_features = [row for row in read_csv(ROOT / "data/features/basic_features.csv")
                      if row["sample_id"] in train_ids]
    examples = _examples(folds["train"])
    _population_plots(plt, stats)
    _signal_plots(plt, examples)
    _condition_plots(plt, train_features, examples)
    print(f"生成数据分布、波形、幅度谱、特征分布和 MFCC 图，检查 {len(examples)} 条示例录音。", flush=True)
