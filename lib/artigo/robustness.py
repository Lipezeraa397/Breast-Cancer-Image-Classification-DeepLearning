"""Fundo sintético só no teste. McNemar pareado no paciente, Holm na família travada."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from lib.artigo.protocol import ROBUSTNESS_MODELS, ROBUSTNESS_MODES, ProtocolError
from lib.backgrounds import holm_bonferroni, mcnemar_test


def robustness_pairs() -> list[tuple[str, str]]:
    return [(model, mode) for model in ROBUSTNESS_MODELS for mode in ROBUSTNESS_MODES]


def correct_vector(frame: pd.DataFrame, patient_order: Iterable[str]) -> np.ndarray:
    ordered = frame.set_index(frame["patient_id"].astype(str)).loc[list(patient_order)]
    return (ordered["y_true"].to_numpy().astype(int) == ordered["y_pred"].to_numpy().astype(int))


def mcnemar_family(
    clean: dict[str, pd.DataFrame],
    corrupted: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    pairs = robustness_pairs()
    if len(pairs) != 12:
        raise ProtocolError("a família de robustez deixou de ter 12 testes")
    rows = []
    for model, mode in pairs:
        if model not in clean or (model, mode) not in corrupted:
            raise ProtocolError(f"falta o par de robustez {model} / {mode}")
        order = sorted(clean[model]["patient_id"].astype(str))
        stats = mcnemar_test(correct_vector(clean[model], order), correct_vector(corrupted[(model, mode)], order))
        rows.append({"modelo": model, "fundo": mode, "referencia": "none", **stats})
    adjusted = holm_bonferroni([row["p_exact"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["p_holm"] = p_value
        row["familia"] = "robustez"
    return pd.DataFrame(rows)
