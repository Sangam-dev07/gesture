import os
import pickle
from typing import List, Optional

import numpy as np
from sklearn.neighbors import KNeighborsClassifier


MODEL_PATH = os.path.join("models", "asl_classifier.pkl")


class ASLClassifier:
    def __init__(self) -> None:
        self.model: Optional[KNeighborsClassifier] = None
        self.labels: Optional[List[str]] = None
        self._ensure_dirs()
        self.load()

    def _ensure_dirs(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    def predict(self, features: List[float]) -> Optional[str]:
        if not self.model:
            return None
        X = np.array(features, dtype=np.float32).reshape(1, -1)
        pred = self.model.predict(X)[0]
        return str(pred)

    def fit(self, X: List[List[float]], y: List[str]) -> None:
        if not X or not y:
            return
        Xn = np.array(X, dtype=np.float32)
        self.model = KNeighborsClassifier(n_neighbors=min(5, len(y)))
        self.model.fit(Xn, y)
        self.labels = sorted(set(y))
        self.save()

    def save(self) -> None:
        if not self.model:
            return
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": self.model, "labels": self.labels}, f)

    def load(self) -> None:
        if not os.path.exists(MODEL_PATH):
            self.model = None
            self.labels = None
            return
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
            self.model = data.get("model")
            self.labels = data.get("labels")