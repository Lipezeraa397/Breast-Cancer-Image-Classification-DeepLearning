"""Métricas tile/paciente + bootstrap (F1-macro)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def macro_f1(y_true, y_pred, n_classes: int = 5) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0:
        return 0.0
    return float(f1_score(yt, yp, average="macro", labels=list(range(n_classes)), zero_division=0))


def accuracy(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0:
        return 0.0
    return float((yt == yp).mean())


def balanced_accuracy(y_true, y_pred, n_classes: int = 5) -> float:
    """Média dos recalls por classe (TCC1: ignora classe sem suporte)."""
    cm = confusion(y_true, y_pred, n_classes)
    recalls = []
    for i in range(cm.shape[0]):
        row_sum = float(cm[i].sum())
        if row_sum > 0:
            recalls.append(cm[i, i] / row_sum)
    return float(np.mean(recalls)) if recalls else 0.0


def per_class_f1(y_true, y_pred, class_names) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    out: dict[str, float] = {}
    for i, name in enumerate(class_names):
        out[str(name)] = (
            float(f1_score(yt, yp, average=None, labels=[i], zero_division=0)[0]) if yt.size else 0.0
        )
    return out


def bootstrap_f1_patient(
    y_true,
    y_pred,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    n_classes: int = 5,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    if n == 0:
        return {"f1_mean": 0.0, "f1_lo": 0.0, "f1_hi": 0.0}
    rng = np.random.default_rng(int(seed))
    vals = [macro_f1(yt[ix], yp[ix], n_classes) for ix in (rng.integers(0, n, size=n) for _ in range(int(n_boot)))]
    arr = np.asarray(vals, dtype=float)
    return {
        "f1_mean": float(arr.mean()),
        "f1_lo": float(np.quantile(arr, 0.025)),
        "f1_hi": float(np.quantile(arr, 0.975)),
    }


def confusion(y_true, y_pred, n_classes: int = 5) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def confusion_as_frame(y_true, y_pred, class_names) -> pd.DataFrame:
    names = [str(x) for x in class_names]
    cm = confusion(y_true, y_pred, n_classes=len(names))
    return pd.DataFrame(cm, index=names, columns=names)
