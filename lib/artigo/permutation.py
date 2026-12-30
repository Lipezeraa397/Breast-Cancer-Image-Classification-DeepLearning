"""Permuta rótulos de paciente, refaz a partição e retreina. O encoder não entra de novo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.artigo.aggregators import run_aggregator
from lib.artigo.metrics import average_seeds, load_oof, macro_f1
from lib.artigo.protocol import CLASS_NAMES, ProtocolError, permutation_output_name
from lib.artigo.splits import make_repeated_splits

Cfg = dict[str, Any]


def permute_labels(patients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = patients.drop_duplicates("patient_id").reset_index(drop=True).copy()
    original = out["label_idx"].to_numpy().copy()
    shuffled = original.copy()
    rng.shuffle(shuffled)
    guard = 0
    while np.array_equal(shuffled, original) and guard < 20 and len(original) > 1:
        rng.shuffle(shuffled)
        guard += 1
    if np.array_equal(shuffled, original):
        raise ProtocolError("a permutação devolveu o rótulo original")
    if sorted(shuffled.tolist()) != sorted(original.tolist()):
        raise ProtocolError("a permutação não preservou as contagens")
    out["label_idx"] = shuffled.astype(int)
    out["pam50"] = [CLASS_NAMES[int(i)] for i in shuffled]
    return out


def p_value(observed: float, nulls: list[float]) -> float:
    if not nulls:
        raise ProtocolError("distribuição nula vazia")
    hits = sum(float(value) >= float(observed) for value in nulls)
    return (1.0 + hits) / (1.0 + len(nulls))


def score_oof_directory(directory: Path, model: str) -> tuple[float, pd.Series]:
    averaged = average_seeds(load_oof(directory, model))
    return macro_f1(averaged["y_true"], averaged["y_pred"]), averaged["y_true"]


def run_permutation(
    *,
    cfg: Cfg,
    patients: pd.DataFrame,
    store,
    observed: float,
    out_dir: Path,
    family: str,
    extractor: str,
    n: int,
    exploratory: bool,
    seed: int = 42,
    grid: list[dict] | None = None,
    max_epochs: int | None = None,
    init_seeds_refit: int | None = None,
    outer_folds: int | None = None,
    inner_folds: int | None = None,
    split_seeds: list[int] | None = None,
    allow_fallback: bool = False,
) -> pd.DataFrame:
    """Reexecuta partição e treino. A pontuação do nulo usa o rótulo permutado."""
    name = permutation_output_name(n, exploratory=exploratory)
    if not bool(cfg["statistics"]["permutation_scores_permuted_labels"]):
        raise ProtocolError("o nulo tem de ser pontuado com o rótulo permutado")
    if not bool(cfg["statistics"]["permutation_resplits"]):
        raise ProtocolError("a permutação tem de refazer a partição")
    rng = np.random.default_rng(int(seed))
    rows = []
    out_dir = Path(out_dir)
    for index in range(int(n)):
        permuted = permute_labels(patients, rng)
        spec = make_repeated_splits(
            permuted,
            outer_folds=int(outer_folds or cfg["splits"]["outer_folds"]),
            inner_folds=int(inner_folds or cfg["splits"]["inner_folds"]),
            seeds=list(split_seeds or cfg["splits"]["seeds"]),
            stratify=str(cfg["splits"]["stratify"]),
            fallback=str(cfg["splits"]["fallback_stratify"]),
            allow_fallback=allow_fallback,
        )
        fold_dir = out_dir / f"null_{index:04d}"
        run_aggregator(
            cfg=cfg,
            family=family,
            extractor=extractor,
            store=store,
            patients=permuted,
            splits=spec,
            out_dir=fold_dir,
            grid=grid,
            max_epochs=max_epochs,
            init_seeds_refit=init_seeds_refit,
        )
        score, y_scored = score_oof_directory(fold_dir, f"{extractor}_{family}")
        if not np.array_equal(
            y_scored.to_numpy(),
            permuted.sort_values("patient_id")["label_idx"].to_numpy(),
        ):
            raise ProtocolError("o nulo foi pontuado com um rótulo que não é o permutado")
        rows.append({"replicacao": index, "f1_macro": score, "rotulo": "permutado"})
    frame = pd.DataFrame(rows)
    frame["f1_observado"] = float(observed)
    frame["p"] = p_value(observed, frame["f1_macro"].tolist())
    frame["n"] = int(n)
    frame["exploratoria"] = bool(exploratory)
    dest = out_dir / name
    if dest.exists():
        raise ProtocolError(f"recusa sobrescrever {dest}")
    frame.to_csv(dest, index=False, lineterminator="\n")
    return frame
