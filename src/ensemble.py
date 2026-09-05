"""RF + MLP weighted fusion (paper: 0.4 RF + 0.6 NN)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from src.features import CLASSES

RF_WEIGHT = 0.4
NN_WEIGHT = 0.6


def build_models(n_classes: int = 50) -> tuple[RandomForestClassifier, MLPClassifier]:
    if n_classes > 100:
        hidden = (256, 128)
        n_trees = 25
        depth = 12
        jobs = -1
        batch = 1024
        max_iter = 45
    else:
        hidden = (128, 64)
        n_trees = 250
        depth = 32
        jobs = -1
        batch = 64
        max_iter = 80

    rf = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=depth,
        max_samples=0.2 if n_classes > 100 else None,
        n_jobs=jobs,
        random_state=42,
    )
    nn = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=batch,
        max_iter=max_iter,
        n_iter_no_change=3,
        early_stopping=True,
        random_state=42,
    )
    return rf, nn


class Ensemble:
    def __init__(self, rf, nn, classes: list[str]):
        self.rf = rf
        self.nn = nn
        self.classes = list(classes)

    def _align(self, model, x: np.ndarray) -> np.ndarray:
        p = model.predict_proba(x)
        if p.shape[1] == len(self.classes):
            return p
        out = np.zeros((len(x), len(self.classes)), dtype=np.float32)
        for idx, cls in enumerate(getattr(model, "classes_", [])):
            if cls < len(self.classes):
                out[:, cls] = p[:, idx]
        return out

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        p = RF_WEIGHT * self._align(self.rf, x) + NN_WEIGHT * self._align(self.nn, x)
        return p

    def predict(self, x: np.ndarray) -> tuple[str, float]:
        p = self.predict_proba(x)[0]
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])


def save_ensemble(path: Path, rf, nn, classes: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"rf": rf, "nn": nn, "classes": classes}, path)


def load_ensemble(path: Path) -> Ensemble:
    blob = joblib.load(path)
    return Ensemble(blob["rf"], blob["nn"], blob.get("classes", CLASSES))
