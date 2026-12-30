"""Partições externas e internas. O teste de um fold não entra na seleção."""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from lib.artigo.protocol import (
    CLASS_NAMES,
    ProtocolError,
    assert_disjoint_patients,
)

Cfg = dict[str, Any]


def patient_table(tiles: pd.DataFrame) -> pd.DataFrame:
    need = {"patient_id", "site", "pam50", "label_idx"}
    missing = need - set(tiles.columns)
    if missing:
        raise ProtocolError(f"manifesto sem colunas {sorted(missing)}")
    rows = []
    for pid, group in tiles.groupby(tiles["patient_id"].astype(str), sort=True):
        if int(group["pam50"].nunique()) != 1 or int(group["site"].nunique()) != 1:
            raise ProtocolError(f"{pid} tem mais de um sítio ou mais de um PAM50")
        if int(group["label_idx"].nunique()) != 1:
            raise ProtocolError(f"{pid} tem mais de um índice de classe")
        n_tiles = int(len(group))
        if n_tiles < 1:
            raise ProtocolError(f"{pid} não tem tile")
        rows.append(
            {
                "patient_id": str(pid),
                "site": str(group["site"].iloc[0]),
                "pam50": str(group["pam50"].iloc[0]),
                "label_idx": int(group["label_idx"].iloc[0]),
                "n_tiles": n_tiles,
            }
        )
    out = pd.DataFrame(rows)
    if out["patient_id"].duplicated().any():
        raise ProtocolError("patient_id repetido na tabela de pacientes")
    return out


def _stratum(patients: pd.DataFrame, how: str) -> pd.Series:
    pam = patients["label_idx"].astype(int).astype(str)
    if how == "pam50":
        return pam
    if how == "pam50_site":
        return pam + "_" + patients["site"].astype(str)
    raise ProtocolError(f"estratificação desconhecida: {how}")


def _one_split(patients: pd.DataFrame, *, n_splits: int, seed: int, how: str) -> list[tuple[list[str], list[str]]]:
    y = _stratum(patients, how)
    counts = y.value_counts()
    if int(counts.min()) < int(n_splits):
        raise ProtocolError(
            f"estrato mínimo {int(counts.min())} < {n_splits} em {how}"
        )
    splitter = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    groups = patients["patient_id"].astype(str).to_numpy()
    x = patients["patient_id"].astype(str).to_numpy()
    folds = []
    for train_idx, test_idx in splitter.split(x, y.to_numpy(), groups):
        train_ids = sorted(x[train_idx].tolist())
        test_ids = sorted(x[test_idx].tolist())
        folds.append((train_ids, test_ids))
    return folds


def _split_or_fallback(
    patients: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
    primary: str,
    fallback: str,
    allow_fallback: bool,
) -> tuple[list[tuple[list[str], list[str]]], str]:
    try:
        return _one_split(patients, n_splits=n_splits, seed=seed, how=primary), primary
    except (ProtocolError, ValueError) as exc:
        if not allow_fallback:
            raise ProtocolError(f"estratificação {primary} falhou e o fallback está desligado: {exc}") from exc
        folds = _one_split(patients, n_splits=n_splits, seed=seed, how=fallback)
        return folds, fallback


def make_repeated_splits(
    patients: pd.DataFrame,
    *,
    outer_folds: int,
    inner_folds: int,
    seeds: Iterable[int],
    stratify: str = "pam50_site",
    fallback: str = "pam50",
    allow_fallback: bool = False,
) -> dict[str, Any]:
    frame = patients.drop_duplicates("patient_id").reset_index(drop=True)
    if frame["patient_id"].nunique() != len(frame):
        raise ProtocolError("a partição recebe uma linha por paciente")
    repetitions = []
    for seed in list(seeds):
        outer, outer_how = _split_or_fallback(
            frame,
            n_splits=int(outer_folds),
            seed=int(seed),
            primary=stratify,
            fallback=fallback,
            allow_fallback=allow_fallback,
        )
        folds_out = []
        for fold_i, (train_ids, test_ids) in enumerate(outer):
            pool = frame[frame["patient_id"].astype(str).isin(train_ids)].reset_index(drop=True)
            inner, inner_how = _split_or_fallback(
                pool,
                n_splits=int(inner_folds),
                seed=int(seed) + 1000 * (fold_i + 1),
                primary=stratify,
                fallback=fallback,
                allow_fallback=allow_fallback,
            )
            inner_folds_out = []
            for inner_i, (inner_train, inner_val) in enumerate(inner):
                inner_folds_out.append(
                    {"fold": inner_i, "train": inner_train, "val": inner_val}
                )
            folds_out.append(
                {
                    "fold": fold_i,
                    "train": train_ids,
                    "test": test_ids,
                    "inner_stratify": inner_how,
                    "inner": inner_folds_out,
                }
            )
        repetitions.append({"seed": int(seed), "stratify": outer_how, "folds": folds_out})
    spec = {
        "outer_folds": int(outer_folds),
        "inner_folds": int(inner_folds),
        "seeds": [int(s) for s in seeds],
        "repetitions": repetitions,
    }
    assert_splits(spec, frame, allow_fallback=allow_fallback)
    return spec


def assert_splits(spec: dict[str, Any], patients: pd.DataFrame, *, allow_fallback: bool) -> None:
    all_ids = set(patients["patient_id"].astype(str))
    n = len(all_ids)
    if n == 0:
        raise ProtocolError("coorte vazia")
    labels = patients.drop_duplicates("patient_id").set_index("patient_id")["pam50"].astype(str)
    for rep in spec["repetitions"]:
        seen_test: list[str] = []
        if rep["stratify"] != "pam50_site" and not allow_fallback:
            raise ProtocolError("a repetição externa não usou PAM50 × sítio")
        for fold in rep["folds"]:
            train = [str(x) for x in fold["train"]]
            test = [str(x) for x in fold["test"]]
            assert_disjoint_patients(train, test, where=f"semente {rep['seed']} fold {fold['fold']}")
            if set(train) | set(test) != all_ids:
                raise ProtocolError(f"semente {rep['seed']} fold {fold['fold']} não cobre a coorte")
            if len(test) != len(set(test)) or len(train) != len(set(train)):
                raise ProtocolError("identificador repetido dentro do fold")
            seen_test.extend(test)
            if n % int(spec["outer_folds"]) == 0:
                expect = n // int(spec["outer_folds"])
                if len(test) != expect:
                    raise ProtocolError(
                        f"fold {fold['fold']} tem {len(test)} pacientes de teste; o esperado é {expect}"
                    )
            test_classes = {labels.loc[pid] for pid in test}
            if test_classes != set(CLASS_NAMES) and not allow_fallback and n >= 190:
                raise ProtocolError(f"fold {fold['fold']} não tem as cinco classes no teste")
            for inner in fold["inner"]:
                inner_train = [str(x) for x in inner["train"]]
                inner_val = [str(x) for x in inner["val"]]
                assert_disjoint_patients(
                    inner_train, inner_val, where=f"validação interna fold {fold['fold']}"
                )
                assert_disjoint_patients(inner_train, test, where="validação interna contra o teste")
                assert_disjoint_patients(inner_val, test, where="validação interna contra o teste")
                if not set(inner_train) | set(inner_val) <= set(train):
                    raise ProtocolError("a validação interna saiu do treino externo")
                if set(inner_train) | set(inner_val) != set(train):
                    raise ProtocolError("a validação interna não cobre o treino externo")
        if len(seen_test) != len(set(seen_test)):
            raise ProtocolError(f"semente {rep['seed']}: paciente em dois folds de teste")
        if set(seen_test) != all_ids:
            raise ProtocolError(f"semente {rep['seed']}: há paciente que nunca é teste")


def labels_of(patients: pd.DataFrame) -> dict[str, int]:
    out = {}
    for _, row in patients.drop_duplicates("patient_id").iterrows():
        out[str(row["patient_id"])] = int(row["label_idx"])
    return out
