"""Universo tumoral como sensibilidade. Não restaura saco vazio e não reescolhe o limiar."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from lib.artigo.features import FeatureStore
from lib.artigo.protocol import ProtocolError, assert_disjoint_patients

Cfg = dict[str, Any]


def load_youden(path: Path, *, expected_rounded: float = 0.923) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    threshold = float(payload["threshold"])
    if round(threshold, 3) != float(expected_rounded):
        raise ProtocolError(
            f"o limiar de Youden {threshold} não arredonda para {expected_rounded}; não vou reescolher outro"
        )
    return threshold


def apply_tumor_threshold(
    frame: pd.DataFrame,
    p_tumor: pd.Series,
    threshold: float,
) -> tuple[pd.DataFrame, list[str]]:
    scores = p_tumor.copy()
    scores.index = scores.index.astype(str)
    missing = sorted(set(frame["tile_path"].astype(str)) - set(scores.index))
    if missing:
        raise ProtocolError(f"{len(missing)} tiles sem p_tumor; o primeiro é {missing[0]}")
    kept = frame.loc[frame["tile_path"].astype(str).map(scores) >= float(threshold)].copy()
    dropped = sorted(set(frame["patient_id"].astype(str)) - set(kept["patient_id"].astype(str)))
    return kept, dropped


def restrict_splits(spec: dict, keep: set[str]) -> dict:
    """Mantém os folds primários e só retira pacientes que ficaram sem tile."""
    import copy

    out = copy.deepcopy(spec)
    keep = {str(pid) for pid in keep}
    for rep in out["repetitions"]:
        for fold in rep["folds"]:
            fold["train"] = [pid for pid in fold["train"] if pid in keep]
            fold["test"] = [pid for pid in fold["test"] if pid in keep]
            assert_disjoint_patients(fold["train"], fold["test"], where="sensibilidade")
            if not fold["train"] or not fold["test"]:
                raise ProtocolError("a sensibilidade esvaziou um fold externo")
            for inner in fold["inner"]:
                inner["train"] = [pid for pid in inner["train"] if pid in keep]
                inner["val"] = [pid for pid in inner["val"] if pid in keep]
                assert_disjoint_patients(inner["train"], inner["val"], where="sensibilidade interna")
                if not inner["train"] or not inner["val"]:
                    raise ProtocolError("a sensibilidade esvaziou a validação interna")
    return out


def fixed_from_selection(directory: Path, model: str) -> dict[str, dict]:
    folder = Path(directory) / model
    found = {}
    for path in sorted(folder.glob("seed*_fold*.selection.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = f"{int(payload['seed'])}:{int(payload['fold'])}"
        found[key] = {"hp": payload["hp"], "refit_epochs": payload.get("refit_epochs")}
    if not found:
        raise ProtocolError(f"sem seleção primária para reutilizar em {model}")
    return found


class SliceStore(FeatureStore):
    """Recorta, por paciente, as linhas cujo tile sobreviveu ao limiar."""

    def __init__(self, base: FeatureStore, keep: dict[str, set[str]]):
        super().__init__()
        self.base = base
        self.keep = {str(pid): set(paths) for pid, paths in keep.items()}

    def load(self, patient_id: str):
        pid = str(patient_id)
        matrix = self.base.load(pid)
        ids = self.base.tile_ids(pid)
        chosen = [i for i, tile in enumerate(ids) if tile in self.keep.get(pid, set())]
        if not chosen:
            raise ProtocolError(f"{pid} ficou sem tile na sensibilidade")
        return matrix[chosen]

    def tile_ids(self, patient_id: str) -> list[str]:
        pid = str(patient_id)
        ids = self.base.tile_ids(pid)
        return [tile for tile in ids if tile in self.keep.get(pid, set())]


def p_tumor_by_relative(cache_csv: Path, root: Path) -> pd.Series:
    frame = pd.read_csv(cache_csv, usecols=["path", "p_tumor"])
    from lib.artigo.manifest import relative_tile_path

    keys = [relative_tile_path(path, root) for path in frame["path"].astype(str)]
    return pd.Series(frame["p_tumor"].to_numpy(), index=keys)
