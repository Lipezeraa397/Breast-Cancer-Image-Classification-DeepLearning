"""Mapas de atenção e a ficha cega. Sem o patologista, a figura é ilustração."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.artigo.protocol import CLASS_NAMES, ProtocolError

FICHA_FORBIDDEN = {"pam50", "label", "label_idx", "y_true", "y_pred", "correto", "patient_id", "confidence"}


def top_tiles(weights: np.ndarray, tile_ids: list[str], k: int) -> pd.DataFrame:
    if len(weights) != len(tile_ids):
        raise ProtocolError("pesos de atenção e tiles não têm o mesmo tamanho")
    order = np.argsort(-np.asarray(weights, dtype=float), kind="mergesort")
    chosen = order[: int(k)]
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(chosen) + 1),
            "tile_path": [tile_ids[i] for i in chosen],
            "peso": [float(weights[i]) for i in chosen],
        }
    )


def review_sample(frame: pd.DataFrame, *, k: int = 2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Amostra pré-registada: até k certos e k errados por classe, ficha sem rótulo."""
    need = {"patient_id", "y_true", "y_pred", "confidence"}
    if need - set(frame.columns):
        raise ProtocolError(f"amostra de revisão sem {sorted(need - set(frame.columns))}")
    picked = []
    work = frame.copy()
    work["patient_id"] = work["patient_id"].astype(str)
    work["correto"] = work["y_true"].astype(int).to_numpy() == work["y_pred"].astype(int).to_numpy()
    for class_index in range(len(CLASS_NAMES)):
        pool = work[work["y_true"].astype(int) == class_index]
        for correct in (True, False):
            part = pool[pool["correto"] == correct].sort_values(
                ["confidence", "patient_id"], ascending=[False, True]
            )
            for _, row in part.head(int(k)).iterrows():
                picked.append(row)
    if not picked:
        raise ProtocolError("amostra de revisão vazia")
    table = pd.DataFrame(picked).reset_index(drop=True)
    order = np.random.default_rng(int(seed)).permutation(len(table))
    table = table.iloc[order].reset_index(drop=True)
    table["codigo"] = [f"C{i + 1:03d}" for i in range(len(table))]
    ficha = table.loc[:, ["codigo"]].copy()
    chave = table.loc[:, ["codigo", "patient_id", "y_true", "y_pred", "correto"]].copy()
    chave["pam50"] = chave["y_true"].map(lambda i: CLASS_NAMES[int(i)])
    leaked = FICHA_FORBIDDEN & set(ficha.columns)
    if leaked:
        raise ProtocolError(f"a ficha cega mostra {sorted(leaked)}")
    return ficha, chave
