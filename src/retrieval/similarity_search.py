import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import load_split


def content_sha256(path):
    with open(path, "rb") as audio:
        return hashlib.file_digest(audio, "sha256").hexdigest()


class SimilarityIndex:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.embeddings = data["embeddings"]
            self.metadata = data["metadata"]
            self.variant = data["variant"].item()

    def search(self, embedding, query_path, top_k=5):
        if top_k <= 0:
            return []
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.embeddings.shape[1] or not np.isfinite(vector).all():
            raise ValueError("检索向量与当前课程索引不匹配")
        norm = np.linalg.norm(vector)
        if not norm:
            return []
        similarities = np.clip(self.embeddings @ (vector / norm), -1.0, 1.0)
        digest = content_sha256(query_path)
        ranked = np.argsort(-similarities, kind="stable")
        neighbors = []
        for match in ranked:
            audio_path, label, distance, direction, sample_id, sha = self.metadata[match]
            if sha == digest:
                continue
            neighbors.append({
                "path": str(audio_path), "label": str(label), "distance": str(distance),
                "direction": str(direction), "sample_id": str(sample_id),
                "similarity": float(similarities[match]),
            })
            if len(neighbors) == top_k:
                break
        return neighbors


def build_index(root):
    source = root / "data" / "processed" / "cnn" / "train_embeddings.npz"
    train = load_split(root, "train").set_index("sample_id", verify_integrity=True)
    with np.load(source, allow_pickle=False) as cache:
        sample_ids = [str(value) for value in cache["sample_ids"]]
        vectors = cache["embeddings"].astype(np.float32)
        variant = cache["variant"].item()
    if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != set(train.index):
        raise ValueError("检索缓存的样本与固定训练清单不一致")
    if vectors.ndim != 2 or vectors.shape[0] != len(sample_ids) or not np.isfinite(vectors).all():
        raise ValueError("CNN 检索缓存格式异常")
    paths = train.loc[sample_ids, ["path", "label", "distance", "direction"]]
    metadata = [
        [path, label, distance, direction, sample_id, content_sha256(root / path)]
        for sample_id, (path, label, distance, direction) in paths.iterrows()
    ]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    output = root / "storage" / "embedding_index.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, embeddings=vectors, metadata=np.asarray(metadata, dtype=str), variant=variant
    )
    return output


def evaluate_index(root, top_k=5, limit=None):
    from src.audio import load_audio
    from src.deep_learning.cnn.cnn_model import CNNPredictor

    index = SimilarityIndex(root / "storage" / "embedding_index.npz")
    predictor = CNNPredictor(root, variant=index.variant)
    test = load_split(root, "test")
    if limit is not None:
        test = test.head(limit)
    rows = []
    for row in test.itertuples(index=False):
        path = root / row.path
        neighbors = index.search(predictor.embedding(load_audio(path)), path, top_k)
        relevant = [neighbor["label"] == row.label for neighbor in neighbors]
        rows.append({
            "sample_id": row.sample_id, "path": row.path, "label": row.label,
            "top1": bool(relevant and relevant[0]), "hit_at_k": any(relevant),
            "precision_at_k": sum(relevant) / top_k,
            "neighbors": json.dumps(neighbors, ensure_ascii=False),
        })
    table = pd.DataFrame(rows)
    output = root / "results" / "retrieval"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "test_neighbors.csv", index=False)
    result = {
        "queries": len(table), "index_rows": len(index.metadata), "k": top_k, "variant": index.variant,
        **{metric: float(table[metric].mean()) for metric in ("top1", "hit_at_k", "precision_at_k")},
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建和验证课程录音的余弦检索索引")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    print(build_index(args.root), flush=True)
    if not args.build_only:
        evaluate_index(args.root, args.top_k, args.limit)
