"""Etapa 06 — voto mole no paciente + tabela oficial (+ baseline sempre-LumA)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from lib.common import progress, project_root
from lib.engine import OOF_PRED_NAME
from lib.metrics import accuracy, bootstrap_f1_patient, confusion_as_frame, macro_f1, per_class_f1
from lib.split import PROTOCOL_CV, load_folds, split_protocol

Cfg = dict[str, Any]

LUMA_NAME = "BRCA.LumA"


# -----------------------------------------------------------------------------
# Guarda de universo
# -----------------------------------------------------------------------------
# O YAML declara `eval.universe` (tumor_f5). As predições vêm de CSVs gravados
# pelas etapas 04/05, e nada garantia que tinham sido produzidas nesse universo:
# um CSV antigo, de outro manifesto, seria agregado em silêncio e entraria na
# tabela oficial. Aqui a etapa 06 recusa esse caso.
# -----------------------------------------------------------------------------


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def universe_frame(cfg: Cfg) -> tuple[pd.DataFrame, str]:
    """Tabela de tiles do universo declarado em `eval.universe`."""
    universe = str((cfg.get("eval") or {}).get("universe") or "tumor_f5").lower()
    from lib.datasets import load_holdout, load_qc_manifest, load_universe

    if universe in ("tumor_f5", "f5", "tumor"):
        df = load_universe(cfg)
    elif universe in ("qc", "tiles_qc"):
        df = load_qc_manifest(cfg)
        if "split" not in df.columns:
            from lib.split import apply_holdout

            df = apply_holdout(df, load_holdout(cfg))
    else:
        raise ValueError(f"eval.universe desconhecido: {universe!r} (use tumor_f5 ou qc).")
    return df, universe


def expected_test_paths(cfg: Cfg) -> tuple[set[str], str]:
    """Paths que uma predição legítima pode conter.

    No hold-out, só o split de teste. Na validação cruzada, o universo inteiro
    — cada paciente é teste em exatamente um fold, então o OOF cobre a coorte
    toda sem que nenhum tile tenha sido visto no treino do modelo que o prediz.
    """
    df, universe = universe_frame(cfg)
    if split_protocol(cfg) == PROTOCOL_CV:
        return {_norm_path(p) for p in df["path"].astype(str)}, universe
    test = df.loc[df["split"].astype(str).str.lower() == "test"]
    return {_norm_path(p) for p in test["path"].astype(str)}, universe


def check_universe(
    pred: pd.DataFrame, expected: Optional[set[str]], universe: str, model: str
) -> dict[str, Any]:
    """Levanta se o CSV de predições tiver tile fora do universo de teste."""
    if not expected:
        return {"checked": False}
    got = {_norm_path(p) for p in pred["path"].astype(str)}
    extra = sorted(got - expected)
    if extra:
        raise ValueError(
            f"{model}: {len(extra)} tiles de teste fora do universo '{universe}'. "
            "As predições foram geradas com outro manifesto — não agregue sem re-rodar "
            f"as etapas 04/05. Exemplos: {extra[:3]}"
        )
    return {
        "checked": True,
        "universe": universe,
        "n_pred_tiles": int(len(got)),
        "n_universe_tiles": int(len(expected)),
        "coverage_pct": round(100.0 * len(got) / max(1, len(expected)), 2),
    }

# -----------------------------------------------------------------------------
# Voto mole (soft vote)
# -----------------------------------------------------------------------------
# Cada tile do paciente sai da CNN/Phikon como um vetor de 5 probabilidades
# (softmax: Basal, Her2, LumA, LumB, Normal). Em vez de cada tile "votar" só
# na classe vencedora, o voto mole *média esses vetores* ao longo de todos os
# tiles do mesmo patient_id. O rótulo do paciente é o argmax dessa média.
# -----------------------------------------------------------------------------


def _prob_cols(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("y_prob_")]
    return sorted(cols, key=lambda c: int(str(c).split("_")[-1]))


AGG_METHODS = ("soft_vote", "topk_entropy", "ptumor_weighted", "topk_ptumor")
CALIBRATION_TEMPERATURES = (0.5, 1.0, 1.5, 2.0)
CALIBRATION_TAUS = (0.0, 0.5, 1.0)

_P_TUMOR_MAP: Optional[dict[str, float]] = None


def p_tumor_map() -> dict[str, float]:
    """Cache de p_tumor indexado pelo path normalizado. Lido uma vez por processo."""
    global _P_TUMOR_MAP
    if _P_TUMOR_MAP is None:
        path = project_root() / "results" / "manifests" / "tumor" / "p_tumor_cache.csv"
        mapping: dict[str, float] = {}
        if path.is_file():
            tab = pd.read_csv(path, usecols=["path", "p_tumor"])
            for raw, score in zip(tab["path"].astype(str), tab["p_tumor"]):
                if pd.notna(score):
                    mapping[_norm_path(raw)] = float(score)
        _P_TUMOR_MAP = mapping
    return _P_TUMOR_MAP


def attach_p_tumor(df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta `p_tumor` pelo path. Não altera linhas que já têm valor."""
    out = df.copy()
    if "path" not in out.columns:
        return out
    if "p_tumor" not in out.columns:
        out["p_tumor"] = np.nan
    missing = out["p_tumor"].isna()
    if not bool(missing.any()):
        return out
    lookup = p_tumor_map()
    if not lookup:
        return out
    keys = out.loc[missing, "path"].astype(str).map(_norm_path)
    out.loc[missing, "p_tumor"] = keys.map(lookup).to_numpy()
    return out


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-8, None)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    return -(p * np.log(p)).sum(axis=1)


def _patient_rows(
    df: pd.DataFrame,
    n_classes: int,
    *,
    top_k_percent: Optional[float] = None,
    weight_by_p_tumor: bool = False,
) -> pd.DataFrame:
    """Uma linha por paciente. `n_tiles` é quantos tiles entraram na média."""
    pcols = _prob_cols(df)
    has_fold = "fold" in df.columns
    rows = []
    for pid, g in df.groupby("patient_id", sort=True):
        y_true = int(g["y_true"].mode().iloc[0])
        sub = g
        if top_k_percent is not None and pcols and len(g):
            probs = g[pcols].to_numpy(dtype=float)
            if probs.shape[1] < n_classes:
                probs = np.pad(probs, ((0, 0), (0, n_classes - probs.shape[1])))
            ent = _entropy(probs[:, :n_classes])
            k = max(1, int(np.ceil(float(top_k_percent) * len(g))))
            k = min(k, len(g))
            take = np.argsort(ent, kind="mergesort")[:k]
            sub = g.iloc[take]
        if pcols:
            probs = sub[pcols].to_numpy(dtype=float)
            if probs.shape[1] < n_classes:
                probs = np.pad(probs, ((0, 0), (0, n_classes - probs.shape[1])))
            probs = probs[:, :n_classes]
            if weight_by_p_tumor and "p_tumor" in sub.columns:
                w = sub["p_tumor"].to_numpy(dtype=float)
                w = np.where(np.isfinite(w), np.clip(w, 0.0, None), 0.0)
                if float(np.sum(w)) <= 0.0:
                    mean_p = probs.mean(axis=0)
                else:
                    mean_p = (probs * w[:, None]).sum(axis=0) / float(np.sum(w))
            else:
                mean_p = probs.mean(axis=0)
            y_soft = int(np.argmax(mean_p[:n_classes]))
        else:
            y_soft = int(sub["y_pred"].mode().iloc[0])
            mean_p = np.zeros(n_classes, dtype=float)
        counts = sub["y_pred"].value_counts()
        y_maj = int(counts.idxmax())
        row = {
            "patient_id": str(pid),
            "y_true": y_true,
            "y_pred_soft": y_soft,
            "y_pred_majority": y_maj,
            "n_tiles": int(len(sub)),
            "n_tiles_all": int(len(g)),
        }
        for c in range(n_classes):
            row[f"y_prob_{c}"] = float(mean_p[c]) if c < mean_p.size else 0.0
        if has_fold:
            row["fold"] = int(g["fold"].mode().iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def soft_vote(df: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Média uniforme das softmax. Assinatura estável para as etapas 06, 08 e 11."""
    return _patient_rows(df, n_classes)


def aggregate_patients(
    df: pd.DataFrame,
    n_classes: int,
    cfg: Optional[Cfg] = None,
    *,
    method: Optional[str] = None,
    top_k_percent: Optional[float] = None,
    weight_by_p_tumor: Optional[bool] = None,
) -> pd.DataFrame:
    """Despacha o voto por paciente pedido em `aggregate.method`."""
    agg_cfg = ((cfg or {}).get("aggregate") or {}) if isinstance(cfg, dict) else {}
    name = str(method or agg_cfg.get("method") or "soft_vote").strip().lower()
    if name not in AGG_METHODS:
        opts = ", ".join(AGG_METHODS)
        raise ValueError(f"aggregate.method={name!r} não é suportado. Use um de: {opts}.")
    if name == "soft_vote":
        return _patient_rows(df, n_classes)
    work = df
    weighted = name in ("ptumor_weighted", "topk_ptumor")
    if weight_by_p_tumor is not None:
        weighted = bool(weight_by_p_tumor)
    if weighted and "p_tumor" not in work.columns:
        work = attach_p_tumor(work)
    topk = None
    if name in ("topk_entropy", "topk_ptumor"):
        topk = float(top_k_percent if top_k_percent is not None else agg_cfg.get("top_k_percent") or 0.30)
    return _patient_rows(work, n_classes, top_k_percent=topk, weight_by_p_tumor=weighted)


def class_prior(labels, n_classes: int) -> np.ndarray:
    """Prior de classe com suavização de Laplace, para log(prior) ficar finito."""
    counts = np.bincount(np.asarray(list(labels), dtype=np.int64), minlength=int(n_classes)).astype(float)
    counts = counts + 1.0
    return counts / float(counts.sum())


def apply_calibration(
    patients: pd.DataFrame,
    temperature: float,
    tau: float,
    prior: np.ndarray,
    n_classes: int,
) -> pd.DataFrame:
    """softmax(log p / T + tau * log prior) nas probabilidades já agregadas."""
    out = patients.copy()
    pcols = [f"y_prob_{c}" for c in range(n_classes)]
    if any(c not in out.columns for c in pcols) or out.empty:
        return out
    probs = np.clip(out[pcols].to_numpy(dtype=float), 1e-8, None)
    logits = np.log(probs)
    t = max(float(temperature), 1e-3)
    pi = np.clip(np.asarray(prior, dtype=float), 1e-8, None)
    pi = pi / pi.sum()
    adjusted = logits / t + float(tau) * np.log(pi)[:n_classes]
    adjusted = adjusted - adjusted.max(axis=1, keepdims=True)
    exp = np.exp(adjusted)
    new_p = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-8)
    for c in range(n_classes):
        out[f"y_prob_{c}"] = new_p[:, c]
    out["y_pred_soft"] = new_p.argmax(axis=1).astype(int)
    return out


def select_calibration(
    reference: pd.DataFrame,
    prior: np.ndarray,
    n_classes: int,
) -> tuple[float, float, float]:
    """Escolhe (T, tau) que maximizam o F1-macro no conjunto de referência.

    Se faltar alguma classe na referência, tau fica em 0: o prior estimado
    nesses 20 pacientes não é estável o bastante para deslocar a decisão.
    """
    best = (1.0, 0.0, -1.0)
    if reference is None or reference.empty:
        return best
    present = set(int(v) for v in reference["y_true"].astype(int).unique())
    taus = (0.0,) if len(present) < int(n_classes) else CALIBRATION_TAUS
    for temperature in CALIBRATION_TEMPERATURES:
        for tau in taus:
            adj = apply_calibration(reference, temperature, tau, prior, n_classes)
            score = macro_f1(adj["y_true"], adj["y_pred_soft"], n_classes)
            if score > best[2]:
                best = (float(temperature), float(tau), float(score))
    return best


def train_priors_by_fold(
    folds: pd.DataFrame,
    label_by_patient: dict[str, int],
    n_classes: int,
) -> dict[int, np.ndarray]:
    """Prior de pacientes com role=train em cada fold. Não usa o teste do fold."""
    out: dict[int, np.ndarray] = {}
    role = folds["role"].astype(str).str.lower()
    for fold, g in folds.groupby(folds["fold"].astype(int), sort=True):
        ids = g.loc[role.loc[g.index] == "train", "patient_id"].astype(str)
        labels = [int(label_by_patient[i]) for i in ids if i in label_by_patient]
        out[int(fold)] = class_prior(labels, n_classes)
    return out


def calibrate_oof_nested(
    patients: pd.DataFrame,
    priors: dict[int, np.ndarray],
    n_classes: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Para o fold k, a grelha olha só os outros folds. O fold k não entra."""
    if "fold" not in patients.columns or patients["fold"].nunique() < 2:
        return patients, []
    parts = []
    chosen: list[dict[str, Any]] = []
    for fold, g in patients.groupby(patients["fold"].astype(int), sort=True):
        ref = patients.loc[patients["fold"].astype(int) != int(fold)]
        prior = priors.get(int(fold))
        if prior is None:
            prior = class_prior(ref["y_true"].astype(int).tolist(), n_classes)
        temperature, tau, score = select_calibration(ref, prior, n_classes)
        parts.append(apply_calibration(g, temperature, tau, prior, n_classes))
        chosen.append(
            {
                "fold": int(fold),
                "temperature": temperature,
                "tau": tau,
                "ref_f1": round(float(score), 4),
                "mode": "oof_nested",
            }
        )
    return pd.concat(parts, ignore_index=True), chosen


def calibrate_by_val(
    test_patients: pd.DataFrame,
    val_tiles: pd.DataFrame,
    priors: dict[int, np.ndarray],
    n_classes: int,
    cfg: Optional[Cfg] = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Grelha escolhida na validação do mesmo fold e aplicada só no teste dele."""
    parts = []
    chosen: list[dict[str, Any]] = []
    val_work = attach_p_tumor(val_tiles) if "p_tumor" not in val_tiles.columns else val_tiles
    for fold, g in test_patients.groupby(test_patients["fold"].astype(int), sort=True):
        gval_tiles = val_work.loc[val_work["fold"].astype(int) == int(fold)]
        gval = aggregate_patients(gval_tiles, n_classes, cfg)
        prior = priors.get(int(fold))
        if prior is None:
            prior = class_prior(gval["y_true"].astype(int).tolist(), n_classes) if len(gval) else class_prior([], n_classes)
        temperature, tau, score = select_calibration(gval, prior, n_classes)
        parts.append(apply_calibration(g, temperature, tau, prior, n_classes))
        chosen.append(
            {
                "fold": int(fold),
                "temperature": temperature,
                "tau": tau,
                "ref_f1": round(float(score), 4),
                "mode": "fold_val",
                "n_val_patients": int(gval["patient_id"].nunique()) if len(gval) else 0,
            }
        )
    if not parts:
        return test_patients, chosen
    return pd.concat(parts, ignore_index=True), chosen


def late_fusion(
    frames: dict[str, pd.DataFrame],
    n_classes: int,
    *,
    weights: Optional[dict[str, float]] = None,
    min_folds: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Média ponderada das probabilidades já agregadas por paciente.

    Devolve o frame e a lista de modelos recusados (OOF incompleto).
    """
    usable: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []
    for name, frame in frames.items():
        if frame is None or frame.empty:
            skipped.append(str(name))
            continue
        if "fold" in frame.columns and int(frame["fold"].nunique()) < int(min_folds):
            skipped.append(str(name))
            continue
        if any(f"y_prob_{c}" not in frame.columns for c in range(n_classes)):
            skipped.append(str(name))
            continue
        usable[str(name)] = frame
    if len(usable) < 2:
        raise ValueError(
            "Fusão tardia precisa de pelo menos dois modelos com OOF completo. "
            f"Usáveis: {sorted(usable)}. Recusados: {skipped}."
        )
    ids: Optional[set[str]] = None
    for frame in usable.values():
        got = set(frame["patient_id"].astype(str))
        ids = got if ids is None else (ids & got)
    assert ids is not None
    raw_w = {name: 1.0 for name in usable}
    if weights:
        for name in usable:
            if name in weights and float(weights[name]) > 0:
                raw_w[name] = float(weights[name])
    total_w = float(sum(raw_w.values()))
    norm_w = {name: raw_w[name] / total_w for name in usable}
    rows = []
    ordered = sorted(ids)
    indexed = {name: frame.set_index(frame["patient_id"].astype(str)) for name, frame in usable.items()}
    for pid in ordered:
        acc = np.zeros(n_classes, dtype=float)
        y_true = None
        fold = None
        for name, frame in indexed.items():
            row = frame.loc[pid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            probs = np.asarray([float(row[f"y_prob_{c}"]) for c in range(n_classes)], dtype=float)
            acc += norm_w[name] * probs
            y_true = int(row["y_true"])
            if "fold" in frame.columns:
                fold = int(row["fold"])
        pred = int(np.argmax(acc))
        item = {
            "patient_id": pid,
            "y_true": int(y_true),
            "y_pred_soft": pred,
            "y_pred_majority": pred,
            "n_tiles": 0,
        }
        for c in range(n_classes):
            item[f"y_prob_{c}"] = float(acc[c])
        if fold is not None:
            item["fold"] = fold
        rows.append(item)
    return pd.DataFrame(rows), skipped


# -----------------------------------------------------------------------------
# Item 12 — incerteza reportada junto de cada número
# -----------------------------------------------------------------------------
# O IC 95% do F1-macro de paciente na coorte antiga cobria 0,11 a 0,53, o que
# põe o baseline sempre-LumA (0,12) dentro do intervalo do melhor modelo (0,39).
# Sem intervalo ao lado, qualquer ranking de modelos é indefensável. O bootstrap
# de paciente cobre a incerteza de amostragem; a dispersão entre folds cobre a
# incerteza de *qual* partição saiu — que é a parte que repetir hold-outs mediria
# de forma mais cara e menos eficiente.
# -----------------------------------------------------------------------------


def fold_dispersion(agg: pd.DataFrame, class_names: Sequence[str]) -> dict[str, Any]:
    """F1-macro dentro de cada fold + dispersão entre folds."""
    if "fold" not in agg.columns or agg["fold"].nunique() < 2:
        return {}
    n = len(class_names)
    per = []
    for f, g in agg.groupby("fold", sort=True):
        per.append(
            {
                "fold": int(f),
                "n": int(len(g)),
                "acc": accuracy(g["y_true"].astype(int), g["y_pred_soft"].astype(int)),
                "f1_macro": macro_f1(g["y_true"].astype(int), g["y_pred_soft"].astype(int), n),
            }
        )
    arr = np.asarray([p["f1_macro"] for p in per], dtype=float)
    return {
        "per_fold": per,
        "f1_fold_mean": round(float(arr.mean()), 4),
        "f1_fold_sd": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else 0.0,
        "f1_fold_min": round(float(arr.min()), 4),
        "f1_fold_max": round(float(arr.max()), 4),
    }


# -----------------------------------------------------------------------------
# Item 6C — os pacientes que o filtro tumoral restaurou
# -----------------------------------------------------------------------------
# A etapa 03 devolve todos os tiles QC de um paciente que ficaria com saco
# vazio depois do limiar de Youden. É o comportamento especificado, mas esses
# pacientes entram na tabela oficial com tiles que o cascata classificou como
# não-tumor. Reportar quantos são e como se comportam separadamente é o custo
# mínimo de honestidade — sem isso, o número oficial mistura dois regimes.
# -----------------------------------------------------------------------------


def restored_qc_patients(cfg: Cfg) -> set[str]:
    try:
        df, _ = universe_frame(cfg)
    except FileNotFoundError:
        return set()
    if "restored_qc" not in df.columns:
        return set()
    return set(df.loc[df["restored_qc"].astype(bool), "patient_id"].astype(str))


def restored_qc_breakdown(
    agg: pd.DataFrame, restored: set[str], class_names: Sequence[str]
) -> dict[str, Any]:
    n = len(class_names)
    pid = agg["patient_id"].astype(str)
    mask = pid.isin(restored)
    n_rest = int(mask.sum())
    out: dict[str, Any] = {"n_restored": n_rest, "n_nao_restored": int((~mask).sum())}
    if n_rest:
        sub = agg.loc[mask]
        out["acc_restored"] = accuracy(sub["y_true"].astype(int), sub["y_pred_soft"].astype(int))
        out["n_acertos_restored"] = int(
            (sub["y_true"].astype(int) == sub["y_pred_soft"].astype(int)).sum()
        )
    rest_out = agg.loc[~mask]
    if len(rest_out):
        out["acc_sem_restored"] = accuracy(
            rest_out["y_true"].astype(int), rest_out["y_pred_soft"].astype(int)
        )
        out["f1_macro_sem_restored"] = macro_f1(
            rest_out["y_true"].astype(int), rest_out["y_pred_soft"].astype(int), n
        )
    return out


def always_luma(patients: Sequence[str], y_true: Sequence[int], class_names: Sequence[str]) -> pd.DataFrame:
    luma = 0
    for i, n in enumerate(class_names):
        if str(n) == LUMA_NAME or str(n).endswith("LumA"):
            luma = i
            break
    return pd.DataFrame(
        {
            "patient_id": list(patients),
            "y_true": list(y_true),
            "y_pred_soft": [luma] * len(patients),
            "y_pred_majority": [luma] * len(patients),
            "n_tiles": [0] * len(patients),
        }
    )


def patient_metrics(
    agg: pd.DataFrame,
    class_names: Sequence[str],
    pred_col: str = "y_pred_soft",
    seed: int = 42,
    n_boot: int = 1000,
) -> dict:
    yt = agg["y_true"].astype(int)
    yp = agg[pred_col].astype(int)
    n = len(class_names)
    boot = bootstrap_f1_patient(yt, yp, n_boot=int(n_boot), seed=seed, n_classes=n)
    return {
        "n": int(len(agg)),
        "acc": accuracy(yt, yp),
        "f1_macro": macro_f1(yt, yp, n),
        "f1_ci_lo": boot["f1_lo"],
        "f1_ci_hi": boot["f1_hi"],
        **{f"f1_{k}": v for k, v in per_class_f1(yt, yp, class_names).items()},
    }


MODEL_KEYS = ("resnet50", "efficientnet_b3", "densenet161", "vgg19", "phikon", "uni")


def pred_csv_map(root: Path | None = None, *, protocol: str = PROTOCOL_CV) -> dict[str, Path]:
    """CSVs de predição de tile de cada modelo, conforme o protocolo.

    Na validação cruzada procura o `predicoes_tile_oof.csv` consolidado. Não
    cai para o CSV de um fold isolado: aquele cobre 1/5 da coorte e agregá-lo
    como se fosse o oficial produziria um número silenciosamente errado.
    """
    base = (root or project_root()) / "results" / "checkpoints"
    fname = OOF_PRED_NAME if protocol == PROTOCOL_CV else "predicoes_tile_test.csv"
    found = {k: base / k / fname for k in MODEL_KEYS}
    found = {k: p for k, p in found.items() if p.is_file()}
    legacy = base / "phikon_probe" / fname
    if "phikon" not in found and legacy.is_file():
        found["phikon"] = legacy
    return found


def missing_oof_report(root: Path | None = None) -> list[str]:
    """Modelos que só têm predição de hold-out ou de folds soltos."""
    base = (root or project_root()) / "results" / "checkpoints"
    msgs = []
    for k in MODEL_KEYS:
        d = base / k
        if (d / OOF_PRED_NAME).is_file():
            continue
        folds = sorted(d.glob("fold*/predicoes_tile_test.csv"))
        if folds:
            msgs.append(f"{k}: {len(folds)} fold(s) treinados, OOF não consolidado")
        elif (d / "predicoes_tile_test.csv").is_file():
            msgs.append(f"{k}: só existe predição de hold-out (protocolo antigo)")
    return msgs


def save_confusion_fig(agg: pd.DataFrame, class_names, out_path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_as_frame(agg["y_true"], agg["y_pred_soft"], class_names)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cm.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    short = [str(c).split(".")[-1] for c in class_names]
    ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_yticklabels(short)
    ax.set_xlabel("predito")
    ax.set_ylabel("real")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm.iloc[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_dispersion_fig(table: pd.DataFrame, dispersions: dict, out_path: Path) -> Optional[Path]:
    """F1-macro OOF com IC 95% e os 5 pontos por fold ao lado. Item 12."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in table.to_dict(orient="records")
        if not str(r.get("model", "")).endswith(("_majority", "_soft_vote"))
    ]
    if not rows:
        return None
    labels = [str(r["model"]) for r in rows]
    ys = np.arange(len(labels))
    f1 = np.asarray([float(r.get("f1_macro") or 0.0) for r in rows])
    lo = np.asarray([float(r.get("f1_ci_lo") or 0.0) for r in rows])
    hi = np.asarray([float(r.get("f1_ci_hi") or 0.0) for r in rows])
    fig, ax = plt.subplots(figsize=(7.6, 0.62 * len(labels) + 1.9))
    ax.errorbar(
        f1,
        ys,
        xerr=[np.clip(f1 - lo, 0, None), np.clip(hi - f1, 0, None)],
        fmt="o",
        color="#3b6d9a",
        ecolor="#8fb3cf",
        capsize=4,
        label="F1-macro OOF (IC 95% bootstrap de paciente)",
    )
    shown = False
    for i, m in enumerate(labels):
        per = (dispersions.get(m) or {}).get("per_fold") or []
        if not per:
            continue
        xs = [float(p["f1_macro"]) for p in per]
        ax.scatter(
            xs,
            [ys[i]] * len(xs),
            marker="|",
            s=170,
            color="#b33",
            zorder=3,
            label="F1-macro de cada fold" if not shown else None,
        )
        shown = True
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("F1-macro no paciente")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Incerteza do F1-macro: amostragem (IC) e partição (folds)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_aggregate_report(table: pd.DataFrame, dest: Path, protocol: str) -> None:
    print("=" * 64)
    print("06 - VOTO MOLE NO PACIENTE")
    print("=" * 64)
    print(f"Protocolo: {'validacao cruzada (OOF)' if protocol == PROTOCOL_CV else 'hold-out'}")
    cols = [
        c
        for c in (
            "model",
            "protocol",
            "n",
            "acc",
            "f1_macro",
            "f1_ci_lo",
            "f1_ci_hi",
            "f1_fold_sd",
            "n_restored",
        )
        if c in table.columns
    ]
    print(table.loc[:, cols].to_string(index=False))
    print(f"\nTabela: {dest}")
    print("=" * 64)


def _load_val_tiles(model_dir: Path) -> Optional[pd.DataFrame]:
    """Junta predicoes_tile_val.csv de cada fold. None se faltar algum fold."""
    frames = []
    fold_dirs = sorted(p for p in model_dir.glob("fold*") if p.is_dir())
    if not fold_dirs:
        return None
    for fold_dir in fold_dirs:
        path = fold_dir / "predicoes_tile_val.csv"
        if not path.is_file():
            return None
        frame = pd.read_csv(path)
        suffix = "".join(ch for ch in fold_dir.name if ch.isdigit())
        frame["fold"] = int(suffix) if suffix else -1
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def _label_map(patients: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for pid, y in zip(patients["patient_id"].astype(str), patients["y_true"].astype(int)):
        out[str(pid)] = int(y)
    return out


def run_aggregate(cfg: Cfg) -> Cfg:
    """Agrega tiles em paciente. A métrica-rainha continua o F1-macro.

    O método oficial vem de aggregate.method. A linha soft_vote fica ao lado
    quando also_log_soft_vote é true. A calibração fold_val só corre se cada
    fold tiver predicoes_tile_val.csv; sem isso não se ajusta no teste.
    Saída: results/relatorios/TABELA_OFICIAL_PACIENTE.csv
    """
    agg_cfg = cfg.get("aggregate") or {}
    method = str(agg_cfg.get("method") or "soft_vote").strip().lower()
    if method not in AGG_METHODS:
        opts = ", ".join(AGG_METHODS)
        raise ValueError(f"aggregate.method={method!r} não é suportado. Use um de: {opts}.")
    names = list(cfg.get("class_names") or [])
    n = int(cfg.get("num_classes") or len(names) or 5)
    seed = int(cfg.get("seed") or 42)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)
    also_maj = bool(agg_cfg.get("also_log_majority", True))
    also_soft = bool(agg_cfg.get("also_log_soft_vote", True))
    calibration = str(agg_cfg.get("prior_calibration") or "none").strip().lower()
    rel = project_root() / "results" / "relatorios"
    rel.mkdir(parents=True, exist_ok=True)
    dest = rel / "TABELA_OFICIAL_PACIENTE.csv"

    protocol = split_protocol(cfg)
    proto_label = "oof_5fold" if protocol == PROTOCOL_CV else "hold-out"
    preds = pred_csv_map(protocol=protocol)
    if not preds:
        pend = missing_oof_report()
        detalhe = ("\n  " + "\n  ".join(pend)) if pend else ""
        raise FileNotFoundError(
            f"Nenhum {OOF_PRED_NAME if protocol == PROTOCOL_CV else 'predicoes_tile_test.csv'}. "
            "Rode os notebooks 04, 05 e 051." + detalhe
        )
    for msg in missing_oof_report():
        print(f"[06] AVISO: {msg}")
    order = list((cfg.get("cnn") or {}).get("model_order") or []) + ["phikon", "uni"]
    ordered = [k for k in order if k in preds] + [k for k in preds if k not in order]

    try:
        expected, universe = expected_test_paths(cfg)
    except FileNotFoundError as exc:
        print(f"[06] AVISO: universo não verificável ({exc}). Agregando sem a guarda.")
        expected, universe = set(), str((cfg.get("eval") or {}).get("universe") or "tumor_f5")
    restored = restored_qc_patients(cfg)

    rows = []
    figs = []
    universe_checks: dict[str, Any] = {}
    dispersions: dict[str, Any] = {}
    restored_rows: list[dict[str, Any]] = []
    luma_done = False
    etapa = progress(total=len(ordered), desc="06 — voto paciente")
    try:
        try:
            folds_tab = load_folds(cfg)
        except FileNotFoundError:
            folds_tab = None
        for name in ordered:
            df = attach_p_tumor(pd.read_csv(preds[name]))
            universe_checks[name] = check_universe(df, expected, universe, name)
            base_soft = soft_vote(df, n)
            agg = aggregate_patients(df, n, cfg)
            if calibration == "fold_val" and "fold" in agg.columns and folds_tab is not None:
                val_tiles = _load_val_tiles(preds[name].parent)
                if val_tiles is None:
                    print(
                        f"[06] {name}: prior_calibration=fold_val sem predicoes_tile_val.csv. "
                        "A tabela fica sem calibração (não se ajusta no teste)."
                    )
                else:
                    priors = train_priors_by_fold(folds_tab, _label_map(agg), n)
                    agg, chosen = calibrate_by_val(agg, val_tiles, priors, n, cfg)
                    if chosen:
                        pd.DataFrame(chosen).to_csv(
                            rel / f"{name}_calibracao.csv", index=False, encoding="utf-8-sig"
                        )
            elif calibration == "oof_nested" and "fold" in agg.columns and folds_tab is not None:
                priors = train_priors_by_fold(folds_tab, _label_map(agg), n)
                agg, chosen = calibrate_oof_nested(agg, priors, n)
                if chosen:
                    pd.DataFrame(chosen).to_csv(
                        rel / f"{name}_calibracao.csv", index=False, encoding="utf-8-sig"
                    )
            agg.to_csv(rel / f"{name}_paciente.csv", index=False, encoding="utf-8-sig")
            if not luma_done:
                base = always_luma(agg["patient_id"], agg["y_true"], names)
                met = patient_metrics(base, names, seed=seed, n_boot=n_boot)
                rows.append({"model": "sempre_LumA", "protocol": proto_label, "aggregate": "baseline", **met})
                luma_done = True
            met = patient_metrics(agg, names, seed=seed, n_boot=n_boot)
            disp = fold_dispersion(agg, names)
            dispersions[name] = disp
            rest = restored_qc_breakdown(agg, restored, names)
            restored_rows.append({"model": name, **rest})
            rows.append(
                {
                    "model": name,
                    "protocol": proto_label,
                    "aggregate": method,
                    **met,
                    **{k: v for k, v in disp.items() if k != "per_fold"},
                    **{k: rest.get(k) for k in ("n_restored", "acc_restored", "f1_macro_sem_restored")},
                }
            )
            if also_soft and method != "soft_vote":
                soft_met = patient_metrics(base_soft, names, seed=seed, n_boot=n_boot)
                rows.append({"model": f"{name}_soft_vote", "protocol": proto_label, "aggregate": "soft_vote", **soft_met})
            if also_maj:
                maj = patient_metrics(agg, names, pred_col="y_pred_majority", seed=seed, n_boot=n_boot)
                rows.append({"model": f"{name}_majority", "protocol": proto_label, "aggregate": "majority", **maj})
            fig = save_confusion_fig(
                agg,
                names,
                rel / f"cm_paciente_{name}.png",
                f"{name} — paciente ({method}, {proto_label})",
            )
            figs.append(str(fig))
            etapa.update(1)
    finally:
        etapa.close()

    table = pd.DataFrame(rows)
    table.to_csv(dest, index=False, encoding="utf-8-sig")
    pd.DataFrame(restored_rows).to_csv(
        rel / "TABELA_RESTORED_QC.csv", index=False, encoding="utf-8-sig"
    )
    per_fold_rows = [
        {"model": m, **p} for m, d in dispersions.items() for p in (d.get("per_fold") or [])
    ]
    if per_fold_rows:
        pd.DataFrame(per_fold_rows).to_csv(
            rel / "TABELA_POR_FOLD.csv", index=False, encoding="utf-8-sig"
        )
    disp_fig = save_dispersion_fig(table, dispersions, rel / "dispersao_f1_paciente.png")
    print_aggregate_report(table, dest, protocol)
    if restored:
        print(f"[06] {len(restored)} pacientes com tiles restaurados pelo filtro tumoral (item 6C)")
        print(f"     detalhe em {rel / 'TABELA_RESTORED_QC.csv'}")
    return {
        "ok": True,
        "status": "ok",
        "stage": "06",
        "protocol": protocol,
        "n_models": int(len(ordered)),
        "table_path": str(dest),
        "confusion_paths": figs,
        "dispersion_fig": str(disp_fig) if disp_fig else None,
        "per_fold_path": str(rel / "TABELA_POR_FOLD.csv") if per_fold_rows else None,
        "restored_qc_path": str(rel / "TABELA_RESTORED_QC.csv"),
        "n_restored_qc_patients": int(len(restored)),
        "fold_dispersion": dispersions,
        "models": ordered,
        "universe": universe,
        "universe_checks": universe_checks,
        "table_preview": table.to_dict(orient="records"),
    }
