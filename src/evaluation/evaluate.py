import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audio import features, load_audio
from src.evaluation.metrics import METADATA, load_split, scores, write_class_report, write_matrix
from src.services.prediction_service import (
    BEATS_REQUIRING_BASE_WEIGHTS, BEATS_WEIGHTS, MODEL_ARTIFACTS, PredictionService,
)

DISPLAY = {"knn": "KNN", "svm": "SVM", "cnn": "CNN", "beats": "BEATs",
           "beats_partial": "BEATs 部分微调", "beats_full": "BEATs 全参数微调",
           "beats_optimized": "BEATs 优化版"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_predictions(root, method, test):
    predictions = pd.read_csv(
        root / "results" / "predictions" / f"{method}.csv", dtype=str, keep_default_na=False
    )
    rows = predictions.set_index("sample_id", verify_integrity=True)
    expected = test.set_index("sample_id", verify_integrity=True)
    if set(rows.index) != set(expected.index):
        raise ValueError(f"{method} 的样本与固定测试集不一致")
    expected_order = rows.loc[expected.index].reset_index()
    if not expected_order[METADATA].equals(test[METADATA]):
        raise ValueError(f"{method} 的预测元数据与固定测试集不一致")
    if not expected_order["prediction"].isin(test["label"]).all():
        raise ValueError(f"{method} 的预测中存在课程标签表之外的类别")
    return expected_order


def benchmark(root, names, count):
    from torch import set_num_threads

    set_num_threads(4)
    candidates = load_split(root, "val")
    subset = candidates.sample(n=min(count, len(candidates)), random_state=2026)
    signals = [load_audio(root / path) for path in subset["path"]]
    service = PredictionService(root)
    output = {}
    for name in names:
        model = service._load(name)
        if name in ("knn", "svm"):
            def predict(signal):
                acoustic = features(signal, mfcc=model["feature_set"] == "enhanced")
                return service._traditional(model, acoustic)
        else:
            predict = model.predict_waveform
        predict(signals[0])
        times = []
        for signal in signals:
            start = perf_counter()
            predict(signal)
            times.append((perf_counter() - start) * 1000)
        output[name] = {
            "cpu_benchmark_samples": len(signals), "cpu_median_ms": float(np.median(times)),
            "cpu_p95_ms": float(np.quantile(times, 0.95)),
        }
        print(f"{name}: CPU p50={output[name]['cpu_median_ms']:.1f}ms", flush=True)
    return output


def variants(root):
    cnn = read_json(root / "models" / "cnn" / "selected.json")["variant"]
    experiments = {"knn": "knn", "svm": "svm", "cnn": f"cnn_{cnn}", "beats": "beats",
                   "beats_partial": "beats_partial"}
    if (root / "results" / "experiments" / "beats_full.json").is_file():
        experiments["beats_full"] = "beats_full"
    if (root / "results" / "experiments" / "beats_optimized.json").is_file():
        experiments["beats_optimized"] = "beats_optimized"
    return experiments


def evaluate(root, count=24):
    results = root / "results"
    test = load_split(root, "test")
    labels = sorted(test["label"].unique())
    experiments = variants(root)
    beats_variants = [experiment for variant, experiment in experiments.items() if variant.startswith("beats")]
    for filename, names in (
        ("cnn_ablation.csv", ("cnn_noaugment", "cnn_augment")),
        ("beats_ablation.csv", beats_variants),
    ):
        entries = []
        for name in names:
            prediction = checked_predictions(root, name, test)
            stat = read_json(results / "experiments" / f"{name}.json")
            entries.append({
                "experiment": name, "test_rows": len(prediction),
                **scores(prediction["label"], prediction["prediction"], labels),
                "validation_macro_f1": stat["best_epoch"]["val_macro_f1"],
                "training_seconds": stat["training_seconds"], "batch_size": stat["batch_size"],
                "precision": stat["precision"], "training_device": stat["device"],
                "gpu_peak_allocated_mib": stat["peak_cuda_allocated_bytes"] / 2**20,
            })
        pd.DataFrame(entries).to_csv(results / filename, index=False)
    timings = benchmark(root, experiments, count)
    summaries, groups, errors = [], [], []
    for key, experiment in experiments.items():
        rows = checked_predictions(root, experiment, test)
        stats = read_json(results / "experiments" / f"{experiment}.json")
        matrix = write_matrix(rows["label"], rows["prediction"], labels,
                              results / "confusion_matrices", key)
        write_class_report(rows["label"], rows["prediction"], labels,
                           results / "per_class" / f"{key}.csv")
        variant = stats.get("variant", stats.get("strategy", experiment))
        validation_f1 = stats.get("validation_macro_f1", stats.get("best_epoch", {}).get("val_macro_f1"))
        if validation_f1 is None:
            raise KeyError(f"{experiment} 缺少用于选择模型的验证集 Macro F1")
        bytes_total = (root / MODEL_ARTIFACTS[key]).stat().st_size
        if key in BEATS_REQUIRING_BASE_WEIGHTS:
            bytes_total += (root / BEATS_WEIGHTS).stat().st_size
        summaries.append({
            "id": key, "model": DISPLAY[key], "variant": variant, "test_rows": len(rows),
            **scores(rows["label"], rows["prediction"], labels),
            "validation_macro_f1": validation_f1,
            "training_seconds": stats.get("training_seconds"),
            "feature_or_embedding_seconds": stats.get("feature_preparation_seconds",
                stats.get("embedding_extraction_seconds", stats.get("extraction_seconds"))),
            "checkpoint_bytes": (root / MODEL_ARTIFACTS[key]).stat().st_size,
            "deployment_weight_bytes": bytes_total,
            "training_device": stats.get("device"), "gpu_name": stats.get("gpu_name"),
            "visible_gpu_count": stats.get("visible_gpu_count"),
            "used_gpu_count": stats.get("used_gpu_count"),
            "gpu_peak_allocated_mib": stats.get("peak_cuda_allocated_bytes", 0) / 2**20,
            "gpu_peak_reserved_mib": stats.get("peak_cuda_reserved_bytes", 0) / 2**20,
            "batch_size": stats.get("batch_size"), "amp": stats.get("amp"),
            **timings[key],
        })
        for field in ("distance", "direction"):
            for value, subset in rows.groupby(field, sort=True):
                if value:
                    groups.append({
                        "id": key, "condition": field, "value": value, "support": len(subset),
                        "classes": subset["label"].nunique(),
                        **scores(subset["label"], subset["prediction"], sorted(set(subset["label"]))),
                    })
        confused = [
            {"id": key, "true": labels[i], "predicted": labels[j], "count": int(matrix[i, j]),
             "true_support": int(matrix[i].sum())}
            for i, j in zip(*np.where(matrix > 0)) if i != j
        ]
        errors.extend(sorted(confused, key=lambda entry: -entry["count"])[:10])
    table = pd.DataFrame(summaries)
    table.to_csv(results / "model_comparison.csv", index=False)
    pd.DataFrame(groups).to_csv(results / "by_condition.csv", index=False)
    pd.DataFrame(errors).to_csv(results / "top_confusions.csv", index=False)
    _plot(table, results)
    best = max(summaries, key=lambda item: item["validation_macro_f1"])
    criterion = [
        row for row in summaries
        if row["validation_macro_f1"] >= best["validation_macro_f1"] - 0.02
    ]
    best_latency = min(row["cpu_median_ms"] for row in criterion)
    within_timer_variation = [
        row for row in criterion if row["cpu_median_ms"] <= best_latency * 1.05
    ]
    selected = min(
        within_timer_variation,
        key=lambda row: (row["deployment_weight_bytes"], -row["validation_macro_f1"]),
    )
    selection = {
        "default": selected["id"], "best_validation": best["id"],
        "rule": "候选模型的验证集 Macro F1 距最佳值不超过 0.02，CPU 中位延迟距候选最短值不超过 5%。"
                "满足条件时优先选择部署文件更小的模型。",
        "benchmark": "固定随机种子从验证集选样，4 个 PyTorch CPU 线程，已解码波形到分类分数，预热后单条推理。",
        "test_used_for_selection": False,
    }
    (results / "deployment.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    _error_doc(root, table, pd.DataFrame(groups), pd.DataFrame(errors), selection)
    print(table[["id", "accuracy", "macro_f1", "validation_macro_f1", "cpu_median_ms"]].to_string(index=False))


def _plot(table, results):
    directory = results / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(table))
    for offset, field, label, color in [
        (-0.18, "accuracy", "Accuracy", "#397e86"), (0.18, "macro_f1", "Macro F1", "#c87d49")
    ]:
        bars = axis.bar(x + offset, table[field], width=0.35, label=label, color=color)
        axis.bar_label(bars, labels=[f"{score:.1%}" for score in table[field]], fontsize=9, padding=4)
    chart_names = {"beats_partial": "BEATs partial", "beats_full": "BEATs full", "beats_optimized": "BEATs optimized"}
    axis.set_xticks(x, [chart_names.get(key, DISPLAY[key]) for key in table["id"]])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Test score")
    axis.legend(loc="lower center", ncols=2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(directory / "model_comparison.png", dpi=150)
    plt.close(figure)


def _error_doc(root, table, groups, errors, selection):
    lines = [
        "# 固定测试集误分类分析", "",
        f"统一口径覆盖 {table['test_rows'].iloc[0]} 条课程录音。Macro 指标对各类别等权，"
        "类内缺失预测记零。距离和方向分组只统计带该标签的样本，分组 Macro F1 对该组实际出现的类别等权。", "",
        f"默认演示模型为 `{selection['default']}`。{selection['rule']}{selection['benchmark']}", "",
    ]
    for row in table.itertuples(index=False):
        mistake = errors[errors["id"] == row.id].head(3)
        pairs = "、".join(
            f"`{item.true}` → `{item.predicted}`（{item.count}/{item.true_support}）"
            for item in mistake.itertuples(index=False)
        )
        lines.append(f"- {row.model} 的 Macro F1 为 {row.macro_f1:.2%}。主要混淆为 {pairs or '无'}。")
    for field, name in (("distance", "距离"), ("direction", "方向")):
        chosen = groups[(groups["id"] == selection["default"]) & (groups["condition"] == field)]
        if chosen.empty:
            continue
        worst = chosen.loc[chosen["accuracy"].idxmin()]
        best = chosen.loc[chosen["accuracy"].idxmax()]
        lines.extend(["", f"默认模型在 {name}分组中，`{worst['value']}` 的准确率最低"
                      f"（{worst['accuracy']:.2%}，n={worst['support']}），"
                      f"`{best['value']}` 最高（{best['accuracy']:.2%}，n={best['support']}）。"])
    lines.extend(["", "非零距离在全库仅覆盖 `ak`、`m4` 和 `m24`，`0m` 与 `center` 支持集重合。"
                  "条件分组内类别构成及样本量不同，汇总差异不能单独归因于录音距离或方向。",
                  "每类指标、分组支持量和误分类计数在 `results/` 可复核。", "", "## 消融实验", ""])
    mfcc = pd.read_csv(root / "results" / "mfcc_ablation.csv")
    for model, data in mfcc.groupby("model", sort=True):
        values = data.set_index("variant")["macro_f1"]
        lines.append(
            f"- {model} 加入 MFCC 后，Macro F1 从 {values['basic']:.2%} 到 {values['enhanced']:.2%}。"
        )
    lines.append("MFCC 汇总 Mel 能量的对数频谱包络，能补充单一质心和带宽难以表达的频谱形状。")
    cnn = pd.read_csv(root / "results" / "cnn_ablation.csv").set_index("experiment")
    lines.append(
        f"训练时的时间和频带遮挡使 CNN 测试 Macro F1 从 {cnn.loc['cnn_noaugment', 'macro_f1']:.2%}"
        f" 变为 {cnn.loc['cnn_augment', 'macro_f1']:.2%}。学习曲线在 `results/cnn/`。"
    )
    beats = pd.read_csv(root / "results" / "beats_ablation.csv").set_index("experiment")
    lines.append(
        f"BEATs 最后一层微调的测试 Macro F1 为 {beats.loc['beats_partial', 'macro_f1']:.2%}，"
        f"冻结方案为 {beats.loc['beats', 'macro_f1']:.2%}。"
    )
    if "beats_full" in beats.index:
        full = beats.loc["beats_full"]
        change = 100 * (full["macro_f1"] - beats.loc["beats_partial", "macro_f1"])
        lines.append(
            f"BEATs 全参数微调的验证集 Macro F1 为 {full['validation_macro_f1']:.2%}，"
            f"测试 Macro F1 为 {full['macro_f1']:.2%}。相对末层微调变化 {change:+.2f} 个百分点。"
        )
    if "beats_optimized" in beats.index:
        optimized = beats.loc["beats_optimized"]
        lines.append(
            f"优化 BEATs 的测试准确率为 {optimized['accuracy']:.2%}，Macro F1 为 {optimized['macro_f1']:.2%}。"
            "候选的验证指标及配对结果见 results/beats_search/。"
        )
    lines.append("最终入口按验证集和 CPU 延迟规则选择。")
    neighbors_path = root / "results" / "retrieval" / "test_neighbors.csv"
    if neighbors_path.is_file():
        neighbors = pd.read_csv(neighbors_path, dtype={"sample_id": str}).set_index("sample_id")
        predictions = pd.read_csv(
            root / "results" / "predictions" / (variants(root)["cnn"] + ".csv"),
            dtype={"sample_id": str},
        )
        mistakes = predictions[predictions["label"] != predictions["prediction"]]
        lines.extend(["", "## 使用相似样本检查 CNN 误分类", ""])
        if not mistakes.empty:
            subset = neighbors.loc[mistakes["sample_id"]]
            lines.append(
                f"在 {len(subset)} 条 CNN 误分类录音中，训练库前 5 项包含真实类别的比例是 "
                f"{subset['hit_at_k'].mean():.2%}。"
            )
            for row in mistakes.head(3).itertuples(index=False):
                matches = json.loads(neighbors.loc[row.sample_id, "neighbors"])
                top = matches[0]
                lines.append(
                    f"- `{Path(row.path).name}` 的真实类别为 `{row.label}`，CNN 预测为 "
                    f"`{row.prediction}`。首个相似样本为 `{Path(top['path']).name}`"
                    f"（类别 `{top['label']}`，余弦相似度 {top['similarity']:.3f}）。"
                )
    lines.append("")
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对固定测试集并统一比较课程模型")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--benchmark-samples", type=int, default=24)
    args = parser.parse_args()
    if args.benchmark_samples < 1:
        parser.error("--benchmark-samples must be positive")
    evaluate(args.root, args.benchmark_samples)
