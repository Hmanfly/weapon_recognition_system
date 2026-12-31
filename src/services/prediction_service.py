import json
from functools import lru_cache
from pathlib import Path
from threading import RLock

import joblib
import pandas as pd

from src.audio import features, load_audio

MODEL_ARTIFACTS = {
    "knn": "models/traditional/knn.joblib",
    "svm": "models/traditional/svm.joblib",
    "cnn": "models/cnn/cnn_best.pth",
    "beats": "models/beats/beats_frozen.pth",
    "beats_partial": "models/beats/beats_partial.pth",
    "beats_full": "models/beats/beats_full.pth",
    "beats_optimized": "models/beats/beats_optimized.pth",
}
BEATS_WEIGHTS = "models/beats/BEATs_iter3_plus_AS2M.pt"
BEATS_REQUIRING_BASE_WEIGHTS = {"beats", "beats_partial"}


class PredictionService:
    def __init__(self, root=None):
        self.root = Path(root or Path(__file__).resolve().parents[2]).resolve()
        self._lock = RLock()

    def available_models(self):
        ids = [
            name for name, artifact in MODEL_ARTIFACTS.items()
            if (self.root / artifact).is_file() and (
                name not in BEATS_REQUIRING_BASE_WEIGHTS or (self.root / BEATS_WEIGHTS).is_file()
            )
        ]
        selection = self.root / "results" / "deployment.json"
        if selection.is_file():
            default = json.loads(selection.read_text(encoding="utf-8")).get("default")
            if default in ids:
                ids.insert(0, ids.pop(ids.index(default)))
        return ids

    @lru_cache(maxsize=12)
    def _load(self, key):
        if key == "retrieval":
            from src.retrieval.similarity_search import SimilarityIndex

            return SimilarityIndex(self.root / "storage" / "embedding_index.npz")
        if key in ("cnn", "retrieval_encoder"):
            from src.deep_learning.cnn.cnn_model import CNNPredictor

            variant = self._load("retrieval").variant if key == "retrieval_encoder" else None
            return CNNPredictor(self.root, variant=variant)
        if key.startswith("beats"):
            from src.deep_learning.beats.beats_classifier import BEATsPredictor

            return BEATsPredictor(self.root, variant=key)
        artifact = "models/distance/distance.joblib" if key == "distance" else MODEL_ARTIFACTS[key]
        return joblib.load(self.root / artifact)

    @staticmethod
    def _traditional(model, feature_values):
        from src.traditional_ml.train import scored_prediction

        columns = model["columns"]
        vector = pd.DataFrame([[feature_values[name] for name in columns]], columns=columns)
        label, score, score_type = scored_prediction(model["pipeline"], vector)
        return str(label[0]), float(score[0]), score_type

    def predict(self, path, model, top_k=5):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"音频文件不存在：{path.name}")
        if path.suffix.lower() != ".mp3":
            raise ValueError("请选择课程 MP3 音频文件")
        if model not in self.available_models():
            raise FileNotFoundError(f"所选模型不可用或缺少权重：{model}")
        signal = load_audio(path)
        with self._lock:
            return self._predict_decoded(path, model, top_k, signal)

    def _predict_decoded(self, path, model, top_k, signal):
        classifier = self._load(model)
        distance_available = (self.root / "models" / "distance" / "distance.joblib").is_file()
        acoustic = features(signal, mfcc=True) if distance_available or model in ("knn", "svm") else None
        if model in ("knn", "svm"):
            label, score, score_type = self._traditional(classifier, acoustic)
        else:
            label, score = classifier.predict_waveform(signal)
            score_type = "未校准 Softmax 分数"
        distance, distance_score, distance_score_type = None, None, None
        if distance_available and label != "nogun":
            distance, distance_score, distance_score_type = self._traditional(
                self._load("distance"), acoustic
            )
        similar = []
        if top_k > 0 and (self.root / "storage" / "embedding_index.npz").is_file():
            index = self._load("retrieval")
            embedding = self._load("retrieval_encoder").embedding(signal)
            similar = index.search(embedding, path, top_k)
        return {
            "label": str(label), "score": float(score), "score_type": score_type,
            "distance": distance, "distance_score": distance_score,
            "distance_score_type": distance_score_type, "similar": similar,
        }
