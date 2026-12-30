"""Etapa 08 — fundos gaussian/blur/black só no teste + McNemar no paciente."""

from __future__ import annotations

import hashlib
import json
from math import erfc, sqrt
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from lib.aggregate import aggregate_patients, patient_metrics, pred_csv_map
from lib.common import apply_torch_runtime, progress, project_root
from lib.datasets import load_universe, make_loader, subset_split
from lib.engine import eval_loader, get_device
from lib.models import is_frozen_probe, normalize_model_key
from lib.split import PROTOCOL_CV, apply_fold, load_folds, n_folds_available, split_protocol
from lib.train_cnn import load_trained_model
from lib.train_probe import load_probe

Cfg = dict[str, Any]


def noise_seed_for_path(src_path: str) -> int:
    h = hashlib.md5(str(src_path).encode("utf-8", errors="replace")).hexdigest()
    return int(h[:8], 16)


class BackgroundTransform:
    """Substitui fundo (luma ≥ 207). Classe no módulo para o DataLoader no Windows."""

    def __init__(self, mode: str, mean: float, std: float, radius: float):
        self.mode = str(mode).lower()
        self.mean = float(mean)
        self.std = float(std)
        self.radius = float(radius)

    def __call__(self, img: Image.Image, src_path: str = "") -> Image.Image:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        lum = arr.mean(axis=2)
        tissue = lum < 207
        h, w = arr.shape[:2]
        if self.mode == "gaussian":
            rng = np.random.default_rng(noise_seed_for_path(src_path))
            fill = np.clip(rng.normal(self.mean, self.std, size=(h, w, 3)), 0, 255).astype(np.uint8)
        elif self.mode == "blur":
            fill = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=self.radius)), dtype=np.uint8)
        elif self.mode == "black":
            fill = np.zeros_like(arr)
        else:
            return img
        out = arr.copy()
        out[~tissue] = fill[~tissue]
        return Image.fromarray(out)


def make_bg_fn(mode: str, cfg: dict[str, Any]) -> Optional[Callable]:
    mode = str(mode).lower()
    if mode in ("none", "", "off"):
        return None
    bg = cfg.get("background") or {}
    return BackgroundTransform(
        mode,
        float(bg.get("noise_mean") or 128.0),
        float(bg.get("noise_std") or 40.0),
        float(bg.get("blur_radius") or 12.0),
    )


# -----------------------------------------------------------------------------
# McNemar pareado
# -----------------------------------------------------------------------------
# O hold-out tem ~39 pacientes e o número de discordantes (n01 + n10) costuma
# ficar abaixo de 10. Nesse regime a aproximação χ² com correção de continuidade
# é inadequada: o p-valor oficial passa a ser o binomial exato de duas caudas.
# O χ² fica registado ao lado, só para comparação.
# -----------------------------------------------------------------------------

CHI2_MIN_DISCORDANT = 25


def mcnemar_test(ok_a: np.ndarray, ok_b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(ok_a, dtype=bool)
    b = np.asarray(ok_b, dtype=bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return {
            "n01": 0,
            "n10": 0,
            "n_discordant": 0,
            "p_exact": 1.0,
            "p_chi2": 1.0,
            "chi2_valid": False,
        }
    from scipy.stats import binomtest

    p_exact = float(binomtest(n01, n, 0.5, alternative="two-sided").pvalue)
    chi = (abs(n01 - n10) - 1.0) ** 2 / float(n)
    return {
        "n01": n01,
        "n10": n10,
        "n_discordant": n,
        "p_exact": p_exact,
        "p_chi2": float(erfc(sqrt(chi / 2.0))),
        "chi2_valid": bool(n >= CHI2_MIN_DISCORDANT),
    }


def mcnemar_pvalue(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    """p-valor exato (compatibilidade com chamadas antigas)."""
    return float(mcnemar_test(ok_a, ok_b)["p_exact"])


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """p-valores ajustados de Holm–Bonferroni, na ordem de entrada.

    São 5 modelos × 3 fundos (gaussian, blur, black) = 15 testes; sem ajuste,
    um p ≈ 0,04 isolado não sustenta afirmação no escrito.
    """
    p = np.asarray(list(pvals), dtype=float)
    m = int(p.size)
    if m == 0:
        return []
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, float((m - rank) * p[idx]))
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


def infer_with_background(
    model,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
    mode: str,
    *,
    device: torch.device,
    batch_size: int,
    model_key: str,
) -> pd.DataFrame:
    """Roda o modelo sobre `test_df` com o fundo `mode` aplicado on-the-fly."""
    n_classes = int(cfg.get("num_classes") or 5)
    fn = make_bg_fn(mode, cfg)
    loader = make_loader(test_df, cfg, is_training=False, batch_size=batch_size, bg_fn=fn)
    pred = eval_loader(model, loader, device, n_classes=n_classes, desc=f"{model_key} {mode}")
    tile_df = pd.DataFrame(
        {
            "path": pred["paths"],
            "patient_id": pred["patients"],
            "y_true": pred["y_true"],
            "y_pred": pred["y_pred"],
        }
    )
    yp = pred["y_prob"]
    for c in range(n_classes):
        tile_df[f"y_prob_{c}"] = yp[:, c]
    return tile_df


def score_background_predictions(
    tiles_by_mode: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    *,
    class_names,
    model_key: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Voto mole + McNemar pareado sobre as predições de cada fundo.

    Recebe os tiles já inferidos porque na validação cruzada eles vêm da
    concatenação dos 5 folds, não de uma passada única.
    """
    n_classes = int(cfg.get("num_classes") or 5)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)
    rows = []
    preds: dict[str, pd.DataFrame] = {}
    for mode, tile_df in tiles_by_mode.items():
        agg = aggregate_patients(tile_df, n_classes, cfg)
        met = patient_metrics(agg, class_names, seed=int(cfg.get("seed") or 42), n_boot=n_boot)
        preds[mode] = agg
        rows.append({"model": model_key, "bg": mode, **met})
        tile_df.to_csv(out_dir / f"{model_key}_{mode}_tiles.csv", index=False, encoding="utf-8-sig")
    extra = []
    base = preds.get("none")
    if base is not None:
        for mode, agg in preds.items():
            if mode == "none":
                continue
            m = base.merge(agg, on="patient_id", suffixes=("_none", f"_{mode}"))
            ok_a = m["y_pred_soft_none"].astype(int) == m["y_true_none"].astype(int)
            ok_b = m[f"y_pred_soft_{mode}"].astype(int) == m[f"y_true_{mode}"].astype(int)
            stats = mcnemar_test(ok_a.to_numpy(), ok_b.to_numpy())
            extra.append(
                {
                    "model": model_key,
                    "pair": f"none_vs_{mode}",
                    "n_patients": int(len(m)),
                    **stats,
                    "p_mcnemar": stats["p_exact"],
                }
            )
    pd.DataFrame(extra).to_csv(out_dir / f"{model_key}_mcnemar.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def run_background_tests(
    model,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    device: torch.device,
    batch_size: int,
    class_names,
    model_key: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Caminho hold-out: um modelo, um split de teste, todos os fundos."""
    modes = list((cfg.get("background") or {}).get("test_modes") or ["none", "gaussian", "blur", "black"])
    tiles_by_mode = {}
    for mode in progress(modes, desc=f"{model_key} fundos", leave=True):
        tiles_by_mode[mode] = infer_with_background(
            model, test_df, cfg, mode, device=device, batch_size=batch_size, model_key=model_key
        )
    return score_background_predictions(
        tiles_by_mode, cfg, class_names=class_names, model_key=model_key, out_dir=out_dir
    )


def run_background_tests_oof(
    cfg: dict[str, Any],
    universe: pd.DataFrame,
    folds_tab: pd.DataFrame,
    *,
    device: torch.device,
    batch_size: int,
    class_names,
    model_key: str,
    out_dir: Path,
    fold_ids,
) -> pd.DataFrame:
    """Caminho validação cruzada: o modelo de cada fold vê só o teste do seu fold.

    Os tiles dos 5 folds são concatenados antes do voto mole, de modo que o
    McNemar é pareado sobre os 192 pacientes da coorte em vez dos ~39 de um
    hold-out. Carregar um só `best.pt` e rodá-lo na coorte inteira daria um
    número inflado, porque 4/5 dos pacientes estariam no treino desse modelo.
    """
    modes = list((cfg.get("background") or {}).get("test_modes") or ["none", "gaussian", "blur", "black"])
    per_mode: dict[str, list[pd.DataFrame]] = {m: [] for m in modes}
    for fi in progress(list(fold_ids), desc=f"{model_key} fundos por fold", leave=True):
        fold_df = apply_fold(universe, folds_tab, fi)
        test_df = subset_split(fold_df, "test")
        if test_df.empty:
            raise RuntimeError(f"{model_key}: teste do fold {fi} vazio.")
        model = _load_any(cfg, model_key, device, fold=fi)
        for mode in modes:
            tile_df = infer_with_background(
                model,
                test_df,
                cfg,
                mode,
                device=device,
                batch_size=batch_size,
                model_key=f"{model_key} fold{fi}",
            )
            tile_df["fold"] = int(fi)
            per_mode[mode].append(tile_df)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    tiles_by_mode = {m: pd.concat(v, ignore_index=True) for m, v in per_mode.items() if v}
    for mode, frame in tiles_by_mode.items():
        dup = frame.groupby("patient_id")["fold"].nunique()
        bad = sorted(dup[dup > 1].index.astype(str).tolist())
        if bad:
            raise ValueError(f"{model_key}/{mode}: pacientes em mais de um fold: {bad[:8]}")
    return score_background_predictions(
        tiles_by_mode, cfg, class_names=class_names, model_key=model_key, out_dir=out_dir
    )


def _probe_section(mk: str) -> str:
    return "uni" if normalize_model_key(mk) == "uni" else "phikon"


def _load_any(cfg: Cfg, mk: str, device, *, fold: Optional[int] = None):
    root = project_root() / "results" / "checkpoints"
    sub = f"fold{int(fold)}" if fold is not None else ""
    if is_frozen_probe(mk):
        section = _probe_section(mk)
        cands = [root / section / sub / "best.pt"]
        if section == "phikon":
            cands.append(root / "phikon_probe" / sub / "best.pt")
        for ckpt in cands:
            if ckpt.is_file():
                return load_probe(cfg, ckpt, device, section=section)
        raise FileNotFoundError(f"ckpt {section} ausente em {cands[0]}")
    ckpt = root / mk / sub / "best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"ckpt {mk} ausente: {ckpt}")
    return load_trained_model(cfg, mk, ckpt, device)


def _batch_for(cfg: Cfg, mk: str) -> int:
    if is_frozen_probe(mk):
        section = _probe_section(mk)
        return int((cfg.get(section) or {}).get("batch_size") or 8)
    micro = (cfg.get("cnn") or {}).get("batch_size_by_model") or {}
    return int(micro.get(mk, 8))


def run_backgrounds(cfg: Cfg, *, models: Optional[list[str]] = None) -> Cfg:
    """Aplica fundos on-the-fly no teste. Não materializa tiles_bg.

    No protocolo oficial (validação cruzada) a inferência corre fold a fold,
    com o `best.pt` de cada fold vendo apenas o teste daquele fold, e as
    predições são concatenadas antes do voto mole e do McNemar.
    Treino/val/teste oficial permanecem 'none'.
    Saída: results/relatorios/background_tests.csv
    """
    bg = cfg.get("background") or {}
    for split in ("train", "val", "test_official"):
        if str(bg.get(split) or "none") != "none":
            raise ValueError(f"Contrato: background.{split} deve ser none.")
    apply_torch_runtime(cfg)
    names = list(cfg.get("class_names") or [])
    df = load_universe(cfg)
    protocol = split_protocol(cfg)
    folds_tab = None
    fold_ids: list[int] = []
    test_df = pd.DataFrame()
    if protocol == PROTOCOL_CV:
        folds_tab = load_folds(cfg)
        fold_ids = list(range(n_folds_available(folds_tab)))
    else:
        test_df = subset_split(df, "test")
        if test_df.empty:
            raise RuntimeError("Split de teste vazio.")
    device = get_device()
    found = pred_csv_map(protocol=protocol)
    order = list(models or (list((cfg.get("cnn") or {}).get("model_order") or []) + ["phikon", "uni"]))
    order = [m for m in order if m in found or m == "phikon"]
    out_dir = project_root() / "results" / "relatorios" / "bg_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = project_root() / "results" / "relatorios"

    frames = []
    mcnemar_frames = []
    etapa = progress(total=len(order), desc="08 — testes de fundo")
    try:
        for mk in order:
            key = normalize_model_key(mk)
            if protocol == PROTOCOL_CV:
                rows = run_background_tests_oof(
                    cfg,
                    df,
                    folds_tab,
                    device=device,
                    batch_size=_batch_for(cfg, key),
                    class_names=names,
                    model_key=key,
                    out_dir=out_dir,
                    fold_ids=fold_ids,
                )
            else:
                model = _load_any(cfg, key, device)
                rows = run_background_tests(
                    model,
                    test_df,
                    cfg,
                    device=device,
                    batch_size=_batch_for(cfg, key),
                    class_names=names,
                    model_key=key,
                    out_dir=out_dir,
                )
                del model
            frames.append(rows)
            mc = out_dir / f"{key}_mcnemar.csv"
            if mc.is_file():
                mcnemar_frames.append(pd.read_csv(mc))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            etapa.update(1)
    finally:
        etapa.close()

    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    dest = rel / "background_tests.csv"
    dest2 = rel / "FUNDOS_TESTE_PACIENTE.csv"
    table.to_csv(dest, index=False, encoding="utf-8-sig")
    table.to_csv(dest2, index=False, encoding="utf-8-sig")
    mc_all = pd.concat(mcnemar_frames, ignore_index=True) if mcnemar_frames else pd.DataFrame()
    mc_dest = rel / "FUNDOS_MCNEMAR_PACIENTE.csv"
    if len(mc_all):
        # Holm sobre a família completa de testes (modelos × fundos).
        mc_all["p_holm"] = holm_bonferroni(mc_all["p_exact"].astype(float).tolist())
        mc_all["signif_holm_05"] = mc_all["p_holm"] < 0.05
        mc_all.to_csv(mc_dest, index=False, encoding="utf-8-sig")
    print("=" * 64)
    print("08 - TESTES DE FUNDO (só teste, on-the-fly)")
    print("=" * 64)
    print(
        "Protocolo: "
        + (
            f"validacao cruzada — modelo de cada fold sobre o teste do fold ({len(fold_ids)} folds)"
            if protocol == PROTOCOL_CV
            else "hold-out"
        )
    )
    if len(table):
        print(table.loc[:, [c for c in ("model", "bg", "n", "acc", "f1_macro") if c in table.columns]].to_string(index=False))
    if len(mc_all):
        print("\nMcNemar pareado no paciente — p exato (binomial), ajuste de Holm")
        cols = [
            c
            for c in ("model", "pair", "n_patients", "n01", "n10", "n_discordant", "p_exact", "p_holm", "signif_holm_05")
            if c in mc_all.columns
        ]
        print(mc_all.loc[:, cols].to_string(index=False))
        if not mc_all["chi2_valid"].any():
            print(
                f"  nota: n_discordant < {CHI2_MIN_DISCORDANT} em todos os pares — "
                "a aproximação χ² não se aplica; use p_exact/p_holm."
            )
    print(f"\nTabela: {dest}")
    print("=" * 64)
    out = {
        "ok": True,
        "status": "ok",
        "stage": "08",
        "protocol": protocol,
        "n_folds": len(fold_ids) if protocol == PROTOCOL_CV else None,
        "table_path": str(dest),
        "mcnemar_path": str(mc_dest) if len(mc_all) else None,
        "n_models": int(len(order)),
        "preview": table.to_dict(orient="records"),
        "mcnemar": mc_all.to_dict(orient="records") if len(mc_all) else [],
    }
    (rel / "background_summary.json").write_text(
        json.dumps({k: v for k, v in out.items() if k not in ("preview", "mcnemar")}, indent=2, default=str),
        encoding="utf-8",
    )
    return out
