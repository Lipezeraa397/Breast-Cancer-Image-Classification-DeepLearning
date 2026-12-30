"""Métricas só depois do treino. O F1 de teste não volta para a seleção."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from lib.artigo.protocol import CLASS_NAMES, PRIMARY_CONTRASTS, ProtocolError, SHORT_NAMES
from lib.backgrounds import holm_bonferroni

PROB = [f"p{i}" for i in range(len(CLASS_NAMES))]


def macro_f1(y_true, y_pred) -> float:
    return float(
        f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASS_NAMES))), zero_division=0)
    )


def per_class_f1(y_true, y_pred) -> dict[str, float]:
    scores = f1_score(y_true, y_pred, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    return {SHORT_NAMES[i]: float(scores[i]) for i in range(len(CLASS_NAMES))}


def bootstrap_f1(y_true, y_pred, *, n: int, seed: int) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    point = macro_f1(y_true, y_pred)
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n), dtype=float)
    size = len(y_true)
    for i in range(int(n)):
        ix = rng.integers(0, size, size=size)
        stats[i] = macro_f1(y_true[ix], y_pred[ix])
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"f1_macro": point, "f1_ic_inf": float(lo), "f1_ic_sup": float(hi)}


def paired_bootstrap_diff(y_true, pred_a, pred_b, *, n: int, seed: int) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n), dtype=float)
    size = len(y_true)
    for i in range(int(n)):
        ix = rng.integers(0, size, size=size)
        diffs[i] = macro_f1(y_true[ix], pred_a[ix]) - macro_f1(y_true[ix], pred_b[ix])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    k_le = int(np.sum(diffs <= 0))
    k_ge = int(np.sum(diffs >= 0))
    p = float(min(1.0, 2.0 * min(k_le, k_ge) / len(diffs)))
    return {
        "diff": float(macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)),
        "diff_ic_inf": float(lo),
        "diff_ic_sup": float(hi),
        "p_bootstrap": p,
    }


def _argmax_frame(proba: pd.DataFrame) -> pd.DataFrame:
    out = proba.copy()
    if out.groupby("patient_id")["y_true"].nunique().max() != 1:
        raise ProtocolError("o mesmo paciente tem dois rótulos no OOF")
    out["y_pred"] = out[PROB].to_numpy().argmax(axis=1).astype(int)
    return out


def average_seeds(oof: pd.DataFrame) -> pd.DataFrame:
    """Média das probabilidades entre sementes de partição. Uma linha por paciente."""
    if oof.empty:
        raise ProtocolError("OOF vazio")
    counts = oof.groupby(["split_seed", "patient_id"]).size()
    if int(counts.max()) != 1:
        raise ProtocolError("paciente repetido dentro da mesma semente de partição")
    rows = []
    for pid, group in oof.groupby(oof["patient_id"].astype(str), sort=True):
        if int(group["y_true"].nunique()) != 1:
            raise ProtocolError(f"{pid} mudou de rótulo entre sementes")
        mean = group[PROB].mean().to_numpy()
        rows.append(
            {
                "patient_id": str(pid),
                "y_true": int(group["y_true"].iloc[0]),
                **{name: float(mean[i]) for i, name in enumerate(PROB)},
            }
        )
    return _argmax_frame(pd.DataFrame(rows))


def f1_by_seed(oof: pd.DataFrame) -> list[float]:
    scores = []
    for _, group in oof.groupby(oof["split_seed"].astype(int), sort=True):
        averaged = average_seeds(group)
        scores.append(macro_f1(averaged["y_true"], averaged["y_pred"]))
    return scores


def load_oof(directory: Path, model: str) -> pd.DataFrame:
    folder = Path(directory) / model
    files = sorted(p for p in folder.glob("seed*_fold*.csv") if not p.stem.endswith("_inits"))
    if not files:
        raise ProtocolError(f"sem OOF para {model} em {folder}")
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def summarize_model(oof: pd.DataFrame, *, bootstrap_n: int, seed: int, support: dict[str, int]) -> dict[str, Any]:
    averaged = average_seeds(oof)
    y = averaged["y_true"].to_numpy()
    pred = averaged["y_pred"].to_numpy()
    boot = bootstrap_f1(y, pred, n=bootstrap_n, seed=seed)
    by_class = per_class_f1(y, pred)
    seed_scores = f1_by_seed(oof)
    fold_scores = []
    for (_, _), group in oof.groupby(["split_seed", "fold"], sort=True):
        fold_scores.append(macro_f1(group["y_true"], group[PROB].to_numpy().argmax(axis=1)))
    row = {
        "modelo": str(oof["model"].iloc[0]),
        "n_pacientes": int(len(averaged)),
        **boot,
        "acuracia_balanceada": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "f1_semente_media": float(np.mean(seed_scores)),
        "f1_semente_dp": float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0,
        "f1_fold_media": float(np.mean(fold_scores)),
        "f1_fold_dp": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
        "nota_instabilidade": "Her2 e Normal têm menos de 20 pacientes; o F1 dessas classes não é estável.",
    }
    for name, score in by_class.items():
        row[f"f1_{name}"] = score
        row[f"n_{name}"] = int(support.get(CLASS_NAMES[SHORT_NAMES.index(name)], 0))
    return row, averaged


def contrast_table(averaged: dict[str, pd.DataFrame], *, n: int, seed: int) -> pd.DataFrame:
    rows = []
    missing = []
    for left, right in PRIMARY_CONTRASTS:
        if left not in averaged or right not in averaged:
            missing.append(f"{left} vs {right}")
            continue
        a = averaged[left].sort_values("patient_id")
        b = averaged[right].sort_values("patient_id")
        if list(a["patient_id"]) != list(b["patient_id"]) or not np.array_equal(a["y_true"], b["y_true"]):
            raise ProtocolError(f"contraste {left} vs {right} não está nos mesmos pacientes")
        stats = paired_bootstrap_diff(a["y_true"], a["y_pred"], b["y_pred"], n=n, seed=seed)
        rows.append({"a": left, "b": right, "familia": "primaria", **stats})
    if missing:
        raise ProtocolError(
            "o Holm primário só corre com os sete contrastes; faltam " + ", ".join(missing)
        )
    adjusted = holm_bonferroni([row["p_bootstrap"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["p_holm"] = p_value
    return pd.DataFrame(rows)


def majority_row(y_true, *, majority_index: int, bootstrap_n: int, seed: int) -> dict[str, Any]:
    pred = np.full(len(y_true), int(majority_index), dtype=int)
    boot = bootstrap_f1(y_true, pred, n=bootstrap_n, seed=seed)
    by_class = per_class_f1(y_true, pred)
    row = {
        "modelo": "referencia_sempre_LumA",
        "n_pacientes": int(len(y_true)),
        **boot,
        "acuracia_balanceada": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(set(y_true)) > 1 else 0.0,
        "nota_instabilidade": "Referência pré-registada. Não entra no Holm.",
    }
    for name, score in by_class.items():
        row[f"f1_{name}"] = score
    return row


def confusion_frame(averaged: pd.DataFrame) -> pd.DataFrame:
    matrix = confusion_matrix(averaged["y_true"], averaged["y_pred"], labels=list(range(len(CLASS_NAMES))))
    return pd.DataFrame(matrix, index=list(SHORT_NAMES), columns=list(SHORT_NAMES))


def site_table(averaged: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    site = patients.drop_duplicates("patient_id").set_index("patient_id")["site"].astype(str)
    frame = averaged.copy()
    frame["site"] = frame["patient_id"].map(site)
    rows = []
    for place, group in frame.groupby("site", sort=True):
        rows.append(
            {
                "modelo": str(group["model"].iloc[0]) if "model" in group.columns else "",
                "site": str(place),
                "n": int(len(group)),
                "f1_macro": macro_f1(group["y_true"], group["y_pred"]),
                "inferencia": "nenhuma",
            }
        )
    return pd.DataFrame(rows)
