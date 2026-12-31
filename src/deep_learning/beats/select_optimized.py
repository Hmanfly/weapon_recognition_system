"""Lock a validation choice, then evaluate that single checkpoint against the original baseline."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

from scipy.stats import binomtest
import torch

from src.deep_learning.beats.optimize import BATCH, RECIPES, SEARCH, batches, build, ranking
from src.deep_learning.common import configure, evaluate, load_model, read_split, save_model, write_json, write_predictions, write_rows


# Each entry is still one deployable model. The specified weight averages
# combine matching parameters, not probabilities or independent predictions.
CANDIDATES = {
    "baseline": ("baseline",),
    **{name: (name,) for name in RECIPES},
    "official_mean": ("augmented", "balanced"),
    "candidate_mean": tuple(RECIPES),
    "all_mean": ("baseline", *RECIPES),
    "continue_mean": ("baseline", "continue"),
}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def weights(root, members):
    def member_path(name):
        if name == "baseline":
            return root / "models/beats/beats_full.pth"
        return root / SEARCH / name / "best.pth"

    base = load_model(member_path(members[0]))
    if len(members) == 1:
        return base
    # Upstream shares some tensor storage between layer state keys. Accumulate
    # into independent copies to avoid modifying a shared parameter repeatedly.
    sums = {k: v.clone() for k, v in base.pop("model").items()}
    for name in members[1:]:
        other = load_model(member_path(name))
        for field in ("split_signature", "source_sha256", "encoder_config", "labels"):
            if other[field] != base[field]:
                raise ValueError(f"Incompatible member {name}: {field}")
        for key, tensor in sums.items():
            if tensor.is_floating_point():
                tensor.add_(other["model"][key])
            elif not torch.equal(tensor, other["model"][key]):
                raise ValueError(f"Non-floating state differs at {key}")
        del other
    for tensor in sums.values():
        if tensor.is_floating_point():
            tensor.div_(len(members))
    base["model"] = sums
    return base


def choose(root, device):
    search = root / SEARCH
    baseline = weights(root, ("baseline",))
    labels = baseline["labels"]
    del baseline
    val = read_split(root, "val")
    data = batches(root, val, labels, device)
    rows = []
    for name, members in CANDIDATES.items():
        checkpoint = weights(root, members)
        model = build(checkpoint).to(device)
        del checkpoint
        result = evaluate(model, data, device, len(labels))
        del model
        row = dict(candidate=name, members="+".join(members), val_rows=len(val),
                   correct=round(result["accuracy"]*len(val)), val_accuracy=result["accuracy"],
                   val_macro_f1=result["macro_f1"], val_loss=result["loss"])
        rows.append(row)
        print(name, row["correct"], row["val_accuracy"], row["val_macro_f1"], flush=True)
    best = max(rows, key=ranking)
    challenger = max((r for r in rows if r["candidate"] != "baseline"), key=ranking)
    checkpoint = weights(root, CANDIDATES[challenger["candidate"]])
    model = build(checkpoint)
    checkpoint["model"] = model.state_dict()  # restore the compact shared representation
    path = root / "models/beats/beats_optimized.pth"
    save_model(path, checkpoint)
    write_rows(search / "validation.csv", rows[0].keys(), rows)
    write_json(search / "selection.json", {
        "ranking": ["val_accuracy", "val_macro_f1", "negative_val_loss"],
        "overall_winner": best["candidate"], "challenger": challenger, "baseline": rows[0],
        "candidates": CANDIDATES, "weight_sha256": sha(path), "test_used": False,
    })


def test_locked(root, device):
    search = root / SEARCH
    selected = json.loads((search / "selection.json").read_text())
    path = root / "models/beats/beats_optimized.pth"
    if sha(path) != selected["weight_sha256"]:
        raise ValueError("The validation-selected checkpoint has changed.")
    checkpoint = load_model(path)
    labels = checkpoint["labels"]
    model = build(checkpoint).to(device)
    del checkpoint
    rows = read_split(root, "test")
    inputs = batches(root, rows, labels, device)
    started = perf_counter()
    result = evaluate(model, inputs, device, len(labels))
    elapsed = perf_counter() - started
    write_predictions(root, "beats_optimized", rows, labels, result["predicted"], result["scores"])
    with (root / "results/predictions/beats_full.csv").open(encoding="utf-8-sig") as f:
        baseline_rows = list(csv.DictReader(f))
    baseline = {r["sample_id"]: r for r in baseline_rows}
    if len(baseline) != len(baseline_rows) or set(baseline) != {r["sample_id"] for r in rows}:
        raise ValueError("Baseline test sample IDs differ.")
    changed = []
    joint = dict(both_correct=0, only_baseline=0, only_optimized=0, both_wrong=0)
    for sample, prediction in zip(rows, result["predicted"], strict=True):
        previous = baseline[sample["sample_id"]]
        if any(previous[k] != sample[k] for k in ("label", "path")):
            raise ValueError("Mismatched paired records.")
        old, new = previous["prediction"], labels[prediction]
        truth = sample["label"]
        key = {(True, True): "both_correct", (True, False): "only_baseline",
               (False, True): "only_optimized", (False, False): "both_wrong"}[old == truth, new == truth]
        joint[key] += 1
        if old != new:
            changed.append(dict(sample_id=sample["sample_id"], truth=truth, baseline=old, optimized=new))
    write_rows(search / "paired_changes.csv", ("sample_id", "truth", "baseline", "optimized"), changed)
    discordant = joint["only_optimized"] + joint["only_baseline"]
    joint["exact_mcnemar_p"] = binomtest(joint["only_optimized"], discordant).pvalue if discordant else 1.
    choice = selected["challenger"]
    runs = {name: json.loads((search / name / "run.json").read_text()) for name in RECIPES}
    members = [name for name in CANDIDATES[choice["candidate"]] if name != "baseline"]
    write_json(root / "results/experiments/beats_optimized.json", {
        "model": "beats_optimized", "strategy": "validation_selected_full_beats",
        "candidate": choice["candidate"], "members": CANDIDATES[choice["candidate"]],
        "best_epoch": choice, "selected_epochs": {n: runs[n]["best_epoch"]["epoch"] for n in members},
        "input_seconds": 3, "batch_size": BATCH, "amp": True, "precision": "bf16", "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(device), "visible_gpu_count": 1, "used_gpu_count": 1,
        "training_seconds": sum(runs[n]["training_seconds"] for n in members),
        "training_time_scope": "sum of new constituent training runs; prior baseline excluded",
        "feature_preparation_seconds": sum(runs[n]["feature_preparation_seconds"] for n in members),
        "peak_cuda_allocated_bytes": max(runs[n]["peak_cuda_allocated_bytes"] for n in members),
        "peak_cuda_reserved_bytes": max(runs[n]["peak_cuda_reserved_bytes"] for n in members),
        "test_batch_seconds": elapsed, "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
        "test_rows": len(rows), "weight_sha256": selected["weight_sha256"], "paired": joint,
    })
    print("selected", choice["candidate"], "test", result["accuracy"], result["macro_f1"], joint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["choose", "test"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    configure(2026, 4)
    (choose if args.stage == "choose" else test_locked)(args.root.resolve(), torch.device("cuda"))
