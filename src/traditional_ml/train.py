import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation.metrics import METADATA, load_split, scores, write_class_report, write_matrix

SEED = 2026
CLASSIFIERS = {
    "knn": [
        KNeighborsClassifier(n_neighbors=k, weights=weight, p=p, n_jobs=1)
        for k in (1, 3, 5, 7, 11) for weight in ("uniform", "distance") for p in (1, 2)
    ],
    "svm": [
        SVC(C=c, gamma=gamma, class_weight=weight, random_state=SEED)
        for c in (0.5, 2, 8, 32) for gamma in ("scale", 0.025, 0.1)
        for weight in (None, "balanced")
    ],
}


def candidate(estimator):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("classifier", estimator),
    ])


def scored_prediction(pipeline, features):
    if isinstance(pipeline.named_steps["classifier"], KNeighborsClassifier):
        # The scikit-learn 1.6 brute-force fast path casts text labels to integers
        # for some contiguous single-sample inputs. Keep the generic reducer.
        with config_context(enable_cython_pairwise_dist=False):
            ratings = pipeline.predict_proba(features)
        indices = ratings.argmax(axis=1)
        return pipeline.classes_[indices], ratings[np.arange(len(indices)), indices], "加权投票占比"
    labels = pipeline.predict(features)
    ratings = pipeline.decision_function(features)
    if ratings.ndim == 1:
        ratings = np.column_stack((-ratings, ratings))
    label_indices = {str(label): idx for idx, label in enumerate(pipeline.classes_)}
    indices = [label_indices[str(label)] for label in labels]
    return labels, ratings[np.arange(len(indices)), indices], "SVM 决策分数"


def read_acoustics(root, feature_set):
    filename = "basic_features.csv" if feature_set == "basic" else "enhanced_features.csv"
    table = pd.read_csv(root / "data" / "features" / filename, dtype={"sample_id": str})
    numeric = [
        column for column in table.columns
        if column.startswith(("rms_", "zcr_", "peak_", "spectral_", "mfcc_"))
    ]
    if len(numeric) < 12 or (feature_set == "enhanced" and not any(
        name.startswith("mfcc_") for name in numeric
    )):
        raise ValueError(f"声学特征列不完整：{filename} / {numeric}")
    indexed = table.set_index("sample_id", verify_integrity=True)
    partitions = {}
    for name in ("train", "val", "test"):
        rows = load_split(root, name)
        values = indexed.loc[rows["sample_id"], numeric].reset_index(drop=True)
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"声学特征含无效数值：{filename} / {name}")
        partitions[name] = (rows, values)
    return numeric, partitions


def tune(candidates, train_x, train_y, val_x, val_y):
    start = perf_counter()
    best_f1, best_pipeline = -1.0, None
    trials = []
    for estimator in candidates:
        pipeline = candidate(estimator).fit(train_x, train_y)
        predicted, _, _ = scored_prediction(pipeline, val_x)
        f1 = scores(val_y, predicted, sorted(set(train_y)))["macro_f1"]
        trials.append({"parameters": estimator.get_params(), "validation_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best_pipeline = f1, pipeline
    return best_pipeline, best_f1, perf_counter() - start, trials


def train(root, only_distance=False):
    result = root / "results"
    for folder in ("predictions", "experiments", "traditional_ml", "distance"):
        (result / folder).mkdir(parents=True, exist_ok=True)
    for folder in ("traditional", "distance"):
        (root / "models" / folder).mkdir(parents=True, exist_ok=True)
    records = []
    if not only_distance:
        for feature_set in ("basic", "enhanced"):
            columns, partitions = read_acoustics(root, feature_set)
            for model, candidates in CLASSIFIERS.items():
                row = _run(
                    root, candidates, partitions, columns, "label", f"{model}_{feature_set}",
                    root / "models" / "traditional" / f"{model}_{feature_set}.joblib",
                    model.upper(), feature_set,
                )
                records.append(row)
        ablation = pd.DataFrame(records)
        ablation.to_csv(result / "mfcc_ablation.csv", index=False)
        for model in CLASSIFIERS:
            rows = [entry for entry in records if entry["model"] == model.upper()]
            selected = max(rows, key=lambda entry: entry["validation_macro_f1"])
            source = root / "models" / "traditional" / f"{selected['key']}.joblib"
            (source.parent / f"{model}.joblib").write_bytes(source.read_bytes())
            (result / "predictions" / f"{model}.csv").write_bytes(
                (result / "predictions" / f"{selected['key']}.csv").read_bytes()
            )
            (result / "experiments" / f"{model}.json").write_text(
                json.dumps(selected, indent=2), encoding="utf-8"
            )

    columns, partitions = read_acoustics(root, "enhanced")
    distance = _run(
        root, CLASSIFIERS["svm"], partitions, columns, "distance", "distance",
        root / "models" / "distance" / "distance.joblib", "SVM", "enhanced",
    )
    pd.DataFrame([distance]).to_csv(result / "distance" / "metrics.csv", index=False)


def _run(root, candidates, partitions, columns, target, key, artifact, model, feature_set):
    (train_rows, train_x), (val_rows, val_x), (test_rows, test_x) = partitions.values()
    train_mask, val_mask, test_mask = (
        rows[target].ne("") for rows in (train_rows, val_rows, test_rows)
    )
    train_y, val_y, test_y = (
        rows.loc[mask, target]
        for rows, mask in ((train_rows, train_mask), (val_rows, val_mask), (test_rows, test_mask))
    )
    pipeline, f1, elapsed, trials = tune(
        candidates, train_x.loc[train_mask], train_y, val_x.loc[val_mask], val_y
    )
    joblib.dump({
        "pipeline": pipeline, "columns": columns, "feature_set": feature_set,
        "target": target, "name": key,
    }, artifact, compress=3)
    start = perf_counter()
    predicted, ratings, _ = scored_prediction(pipeline, test_x.loc[test_mask])
    infer_batch_ms = (perf_counter() - start) * 1000 / len(predicted)
    labels = sorted(set(test_y) | set(train_y))
    prediction = test_rows.loc[test_mask, METADATA].copy()
    prediction["prediction"], prediction["score"] = predicted, ratings
    result = root / "results"
    prediction.to_csv(result / "predictions" / f"{key}.csv", index=False)
    method = "distance" if target == "distance" else "traditional_ml"
    write_matrix(test_y, predicted, labels, result / method, f"{key}_confusion")
    write_class_report(test_y, predicted, labels, result / method / f"{key}_per_class.csv")
    report = {
        "key": key, "model": model, "variant": feature_set, "seed": SEED, "rows": len(predicted),
        "train_rows": len(train_y), "val_rows": len(val_y), "training_seconds": elapsed,
        "inference_batch_ms_per_sample": infer_batch_ms, "model_bytes": artifact.stat().st_size,
        "device": "CPU", "visible_gpu_count": 0, "used_gpu_count": 0, "peak_memory_mb": 0,
        "batch_size": None, "amp": False, "validation_macro_f1": f1,
        **scores(test_y, predicted, labels),
    }
    (result / "experiments" / f"{key}.json").write_text(
        json.dumps({**report, "trials": trials}, indent=2), encoding="utf-8"
    )
    print(f"{key}: val_macro_f1={f1:.4f}, test_macro_f1={report['macro_f1']:.4f}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 KNN、SVM 和独立游戏距离分类器")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--only-distance", action="store_true")
    args = parser.parse_args()
    train(args.root, args.only_distance)
