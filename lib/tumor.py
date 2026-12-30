"""Etapa 03 — filtro tumoral ResNet-18 treinado em BCSS neste projeto.

Se `results/cascata/checkpoints/resnet18_tumor.pt` não existir, a etapa
extrai o BCSS e treina o filtro (lib/bcss_filter.py) antes de scorear o QC.
"""

from __future__ import annotations

from lib.common import apply_seed, apply_torch_runtime, progress, project_root, resolve

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from lib.bcss_filter import ensure_tumor_checkpoint, exclude_prefixes
from lib.datasets import IMAGENET_MEAN, IMAGENET_STD, load_holdout, load_qc_manifest, tumor_manifest_path
from lib.engine import get_device
from lib.split import apply_holdout

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

Cfg = dict[str, Any]


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def load_threshold(path: Path) -> float:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(data.get("threshold") or data.get("val", {}).get("threshold") or 0.4678)


def _build_resnet18_binary() -> nn.Module:
    try:
        m = models.resnet18(weights=None)
    except TypeError:
        m = models.resnet18(pretrained=False)
    m.fc = nn.Linear(int(m.fc.in_features), 2)
    return m


def load_tumor_model(ckpt: Path, device: torch.device) -> nn.Module:
    m = _build_resnet18_binary()
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    state = blob.get("model") if isinstance(blob, dict) and "model" in blob else blob
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        m.load_state_dict(cleaned, strict=False)
    m.to(device)
    m.eval()
    return m


class _PathDS(Dataset):
    def __init__(self, paths, size: int = 224):
        self.paths = list(paths)
        self.tf = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), i


@torch.no_grad()
def score_paths(
    model: nn.Module,
    paths,
    device: torch.device,
    batch_size: int = 32,
    *,
    num_workers: int = 0,
) -> np.ndarray:
    ds = _PathDS(paths)
    nw = max(0, int(num_workers))
    probs = np.zeros(len(paths), dtype=np.float32)

    def _loop(workers: int) -> None:
        loader = DataLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        for xb, ix in progress(loader, desc="03 — scorear p_tumor", leave=True):
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            probs[ix.numpy()] = p

    try:
        _loop(nw)
    except Exception as exc:
        if nw > 0:
            print(f"[tumor] DataLoader workers={nw} falhou ({type(exc).__name__}: {exc}). Retry workers=0.")
            _loop(0)
        else:
            raise
    return probs


def apply_keep_and_restore(
    qc: pd.DataFrame,
    p_tumor: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    work = qc.copy()
    work["p_tumor"] = p_tumor
    keep = work.loc[work["p_tumor"] >= float(threshold)].copy()
    kept_pats = set(keep["patient_id"].astype(str))
    all_pats = set(work["patient_id"].astype(str))
    empty = all_pats - kept_pats
    if empty:
        rest = work.loc[work["patient_id"].astype(str).isin(empty)].copy()
        rest["restored_qc"] = True
        keep["restored_qc"] = False
        keep = pd.concat([keep, rest], ignore_index=True)
    else:
        keep["restored_qc"] = False
    return keep


def _cache_path() -> Path:
    return project_root() / "results" / "manifests" / "tumor" / "p_tumor_cache.csv"


def load_score_cache(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(paths)
    scores = np.full(n, np.nan, dtype=np.float32)
    hit = np.zeros(n, dtype=bool)
    csv_p = _cache_path()
    if not csv_p.is_file():
        return scores, hit
    try:
        df = pd.read_csv(csv_p, usecols=["path", "p_tumor"])
    except Exception:
        return scores, hit
    df = df.drop_duplicates("path", keep="last")
    df["_key"] = df["path"].map(_norm_path)
    wanted = pd.DataFrame({"_key": [_norm_path(p) for p in paths], "_i": np.arange(n)})
    merged = wanted.merge(df[["_key", "p_tumor"]], on="_key", how="left")
    ok = merged["p_tumor"].notna().to_numpy()
    if not ok.any():
        return scores, hit
    idx = merged.loc[ok, "_i"].to_numpy(dtype=int)
    scores[idx] = merged.loc[ok, "p_tumor"].to_numpy(dtype=np.float32)
    hit[idx] = True
    print(f"[tumor] cache: {int(hit.sum())}/{n} tiles reaproveitados")
    return scores, hit


def save_score_cache(paths: list[str], scores: np.ndarray) -> Path:
    dest = _cache_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump = pd.DataFrame({"path": paths, "p_tumor": np.round(scores.astype(float), 6)})
    if dest.is_file():
        old = pd.read_csv(dest)
        dump = pd.concat([old, dump], ignore_index=True)
        dump["_key"] = dump["path"].map(_norm_path)
        dump = dump.drop_duplicates("_key", keep="last").drop(columns=["_key"])
    dump.to_csv(dest, index=False, encoding="utf-8-sig")
    return dest


def _preview_rgb(path: str, side: int = 128) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((side, side))
            return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def save_tumor_figures(df_all: pd.DataFrame, kept: pd.DataFrame, threshold: float, out_dir: Path) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    p = df_all["p_tumor"].to_numpy(dtype=np.float32)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.hist(p, bins=50, color="#3b6d9a", edgecolor="none")
    ax.axvline(threshold, color="#b33", ls="--", lw=1.2, label=f"Youden {threshold:.3f}")
    ax.set_title("p_tumor (ResNet-18 BCSS)")
    ax.set_xlabel("P(tumor)")
    ax.set_ylabel("tiles QC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    hist_p = out_dir / "tumor_hist_p.png"
    fig.savefig(hist_p, dpi=120, bbox_inches="tight")
    plt.close(fig)

    keep_mask = df_all["p_tumor"].to_numpy() >= float(threshold)
    high = df_all.loc[keep_mask].nlargest(4, "p_tumor")
    low = df_all.loc[~keep_mask].nsmallest(4, "p_tumor")
    rest = kept.loc[kept["restored_qc"].astype(bool)].head(0)
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 5.4), constrained_layout=True)

    def _row(row, frame, ylabel):
        for col in range(4):
            ax = axes[row, col]
            if col >= len(frame):
                ax.set_axis_off()
                continue
            r = frame.iloc[col]
            rgb = _preview_rgb(str(r["path"]))
            if rgb is None:
                ax.set_axis_off()
                continue
            ax.imshow(rgb)
            ax.set_title(f"{r.get('site','')} p={float(r['p_tumor']):.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(ylabel, fontsize=9)

    _row(0, high, "MANTIDOS\n(p >= thr)")
    _row(1, low, "DESCARTADOS\n(p < thr)")
    fig.suptitle("Amostras filtro tumoral", fontsize=11)
    samp_p = out_dir / "tumor_samples.png"
    fig.savefig(samp_p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    _ = rest
    return {"hist_path": str(hist_p), "samples_path": str(samp_p)}


def print_tumor_report(summary: dict) -> None:
    print("=" * 64)
    print("03 - FILTRO TUMORAL (ResNet-18 BCSS)")
    print("=" * 64)
    print(f"Threshold  : {summary.get('threshold'):.6f}  (Youden val)")
    print(f"Entrada QC : {summary.get('n_in'):,} tiles")
    print(f"p>=thr     : {summary.get('n_keep_raw'):,}")
    print(f"Restaurados: {summary.get('n_restored_patients')} pacientes (saco vazio → QC completo)")
    print(f"Universo F5: {summary.get('n_out'):,} tiles")
    if summary.get("n_cached"):
        print(f"Cache      : {summary['n_cached']:,} scores reaproveitados")
    print(f"Manifest   : {summary.get('manifest_path')}")
    print("=" * 64)


def _reuse_finished(
    cfg: Cfg,
    dest: Path,
    n_qc: int,
    *,
    threshold: float,
    ckpt: Path,
) -> Optional[dict]:
    """Só reusa se o universo, o limiar E o checkpoint da cascata baterem.

    Validar apenas `n_in` deixava passar troca de checkpoint ou de limiar de
    Youden — a etapa reaproveitava scores de outro modelo em silêncio.
    """
    summ_p = dest.parent / "tumor" / "tumor_summary.json"
    if dest.parent.name != "manifests":
        summ_p = dest.parent / "tumor_summary.json"
    alt = project_root() / "results" / "manifests" / "tumor" / "tumor_summary.json"
    for cand in (summ_p, alt):
        if dest.is_file() and cand.is_file():
            try:
                prev = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not prev.get("ok"):
                continue
            if int(prev.get("n_in") or -1) != int(n_qc):
                print(f"[tumor] universo QC mudou ({prev.get('n_in')} → {n_qc}); recalculando.")
                continue
            prev_thr = prev.get("threshold")
            if prev_thr is None or abs(float(prev_thr) - float(threshold)) > 1e-9:
                print(f"[tumor] threshold mudou ({prev_thr} → {threshold}); recalculando.")
                continue
            if _norm_path(str(prev.get("ckpt") or "")) != _norm_path(str(ckpt)):
                print("[tumor] checkpoint da cascata mudou; recalculando.")
                continue
            print("[tumor] reusando tiles_manifest_tumor.csv")
            print_tumor_report(prev)
            return prev
    return None


def run_tumor_filter(cfg: Cfg, *, force: bool = False, force_train: bool = False) -> Cfg:
    """Scoreia tiles QC com resnet18_tumor.pt e gera o universo tumor_f5.

    Sem checkpoint: extrai BCSS e treina o ResNet-18 neste projeto.
    Bag vazio → restore_qc_all. Normal permanece.
    Saída: results/manifests/tiles_manifest_tumor.csv.
    """
    apply_seed(cfg)
    apply_torch_runtime(cfg)
    train_info = ensure_tumor_checkpoint(cfg, force_train=force_train)
    ckpt = Path(train_info.get("ckpt") or resolve(cfg, "cascata_ckpt"))
    thr = float(train_info["threshold"])
    source = "youden"
    override = (cfg.get("tumor") or {}).get("threshold_override")
    if override is not None and str(override).strip().lower() not in ("", "null", "none"):
        thr = float(override)
        source = "override"
        print(f"[tumor] threshold_override={thr:.4f} (Youden gravado={float(train_info['threshold']):.4f}). Cache de p_tumor reaproveitado.")

    dest = tumor_manifest_path(cfg)
    qc = load_qc_manifest(cfg)
    hold = load_holdout(cfg)
    qc = apply_holdout(qc, hold)
    n_qc = int(len(qc))

    if not force:
        reused = _reuse_finished(cfg, dest, n_qc, threshold=thr, ckpt=Path(ckpt))
        if reused is not None:
            return reused

    tumor_cfg = cfg.get("tumor") or {}
    bs = int(tumor_cfg.get("score_batch_size") or 32)
    nw = int(tumor_cfg.get("score_num_workers", (cfg.get("data") or {}).get("num_workers") or 0) or 0)
    device = get_device()

    etapa = progress(total=3, desc="03 — filtro tumoral")
    summary = None
    try:
        path_list = qc["path"].astype(str).tolist()
        scores, hit = (np.full(n_qc, np.nan, dtype=np.float32), np.zeros(n_qc, dtype=bool))
        if not force:
            scores, hit = load_score_cache(path_list)
        n_cached = int(hit.sum())
        todo = np.flatnonzero(~hit)
        if len(todo):
            model = load_tumor_model(Path(ckpt), device)
            print(f"[tumor] a scorear {len(todo):,} tiles em {device} (batch={bs}, workers={nw})")
            new = score_paths(
                model,
                [path_list[i] for i in todo],
                device,
                batch_size=bs,
                num_workers=nw,
            )
            scores[todo] = new
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        save_score_cache(path_list, scores)
        etapa.update(1)

        kept = apply_keep_and_restore(qc, scores, thr)
        n_keep_raw = int((scores >= thr).sum())
        n_rest = int(kept.loc[kept["restored_qc"].astype(bool), "patient_id"].nunique())
        dest.parent.mkdir(parents=True, exist_ok=True)
        kept.to_csv(dest, index=False, encoding="utf-8-sig")
        etapa.update(1)

        fig_dir = dest.parent / "tumor"
        figs = save_tumor_figures(qc.assign(p_tumor=scores), kept, thr, fig_dir)
        summary = {
            "ok": True,
            "status": "ok",
            "stage": "03",
            "threshold": float(thr),
            "threshold_source": source,
            "ckpt": str(ckpt),
            "n_in": n_qc,
            "n_keep_raw": n_keep_raw,
            "n_out": int(len(kept)),
            "n_restored_patients": n_rest,
            "n_cached": n_cached,
            "n_patients": int(kept["patient_id"].nunique()),
            "manifest_path": str(dest),
            "cache_path": str(_cache_path()),
            "trained_in_project": bool(train_info.get("trained_in_project") or not train_info.get("reused")),
            "exclude_prefixes": train_info.get("exclude_prefixes") or exclude_prefixes(cfg),
            "filter_val_auc": (train_info.get("val") or {}).get("roc_auc") or train_info.get("best_val_auc_at_05"),
            "filter_curves_path": train_info.get("curves_path"),
            **figs,
        }
        (fig_dir / "tumor_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        etapa.update(1)
    finally:
        etapa.close()
    if summary is None:
        raise RuntimeError("filtro tumoral não concluiu")
    print_tumor_report(summary)
    return summary
