"""Treino do filtro tumoral ResNet-18 em BCSS, neste projeto.

Substitui o checkpoint que a cascata antiga gravava em
`Pipeline - Definitva/results_cascata/`. Extração HuggingFace + treino
binário + limiar de Youden no val. Pacientes da coorte oficial (A2 e E2)
ficam de fora do treino para não vazar tecido que a etapa 03 depois scoreia.
"""

from __future__ import annotations

from lib.common import apply_seed, apply_torch_runtime, progress, project_root, resolve

import gc
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from lib.datasets import IMAGENET_MEAN, IMAGENET_STD
from lib.engine import amp_ctx, get_device, make_scaler

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

Cfg = dict[str, Any]

TUMOR_CODES = {1, 20}
IGNORE_CODES = {0, 7}
_TCGA_PAT = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.I)
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
FILTER_CLASSES = ["nao_tumor", "tumor"]


def _resample(name: str):
    src = getattr(Image, "Resampling", Image)
    return getattr(src, name)


def _tcfg(cfg: Cfg) -> dict:
    return dict(cfg.get("tumor") or {})


def exclude_prefixes(cfg: Cfg) -> list[str]:
    """Prefixos TCGA que não entram no treino do filtro (coorte do escrito)."""
    raw = _tcfg(cfg).get("exclude_prefixes")
    if raw:
        return [str(x).upper() for x in raw if str(x).strip()]
    prefs = []
    for c in (cfg.get("paths") or {}).get("cohorts") or []:
        p = str(c.get("barcode_prefix") or "").upper()
        if p:
            prefs.append(p)
    return prefs or ["TCGA-A2-", "TCGA-E2-"]


def is_excluded(patient_id: str, image_id: str, prefixes: Sequence[str]) -> bool:
    blob = f"{patient_id} {image_id}".upper()
    return any(pref.upper() in blob for pref in prefixes if pref)


def bcss_dir(cfg: Cfg) -> Path:
    paths = cfg.get("paths") or {}
    key = "bcss_tiles" if paths.get("bcss_tiles") else None
    if key:
        return resolve(cfg, key)
    return project_root() / "results" / "cascata" / "ext_bcss_tiles"


def ckpt_path(cfg: Cfg) -> Path:
    return resolve(cfg, "cascata_ckpt")


def threshold_path(cfg: Cfg) -> Path:
    return resolve(cfg, "cascata_threshold")


def youden_threshold(y_true, y_prob, fallback: float = 0.50) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float(fallback)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    k = int(np.argmax(tpr - fpr))
    t = float(thr[k])
    if not np.isfinite(t):
        t = float(fallback)
    return float(np.clip(t, 0.05, 0.95))


def patient_split(
    pat_to_label: dict,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[set[str], set[str], set[str]]:
    rng = random.Random(int(seed))
    by_cls: dict[int, list[str]] = defaultdict(list)
    for p, y in pat_to_label.items():
        by_cls[int(y)].append(p)
    tr, va, te = set(), set(), set()
    for lst in by_cls.values():
        rng.shuffle(lst)
        n = len(lst)
        n_tr = int(round(n * train_frac))
        n_va = int(round(n * val_frac))
        if n >= 3:
            n_tr = min(max(1, n_tr), n - 2)
            n_va = min(max(1, n_va), n - n_tr - 1)
        elif n == 2:
            n_tr, n_va = 1, 1
        elif n == 1:
            n_tr, n_va = 1, 0
        tr.update(lst[:n_tr])
        va.update(lst[n_tr : n_tr + n_va])
        te.update(lst[n_tr + n_va :])
    return tr, va, te


def _patient_of(row: dict, image_id: str) -> str:
    for k in ("patient_id", "patient", "case_id"):
        v = row.get(k)
        if v:
            return str(v)
    m = _TCGA_PAT.search(str(image_id))
    return m.group(1) if m else f"UNK_{image_id}"


def _as_rgb(obj) -> np.ndarray:
    if isinstance(obj, Image.Image):
        im = obj.convert("RGB")
    else:
        im = Image.fromarray(np.asarray(obj)).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def _as_mask(obj) -> np.ndarray:
    arr = np.asarray(obj if not isinstance(obj, Image.Image) else obj)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32)


def _save_jpeg(arr: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="JPEG", quality=int(quality), subsampling=0)


def _cap_per_class(rows: list, cap, seed: int) -> list:
    if cap is None or int(cap) <= 0:
        return rows
    rng = random.Random(int(seed))
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    out = []
    for lab, lst in by.items():
        rng.shuffle(lst)
        out.extend(lst[: int(cap)])
        print(f"[bcss] cap {lab}: {len(lst)} → {min(len(lst), int(cap))}")
    return out


def _load_hf_bcss(cfg: Cfg):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "O pacote `datasets` é necessário para baixar o BCSS. "
            "Instale com: pip install datasets"
        ) from exc

    t = _tcfg(cfg)
    ids = [str(t.get("hf_id") or "MedOtter/BCSS"), *list(t.get("hf_fallbacks") or ["Angelou0516/BCSS"])]
    last = None
    for ds_id in ids:
        for extra in ({}, {"trust_remote_code": True}):
            for base in (dict(split="train", keep_in_memory=False), dict(keep_in_memory=False)):
                kw = dict(base)
                kw.update(extra)
                cache = os.environ.get("HF_DATASETS_CACHE")
                if cache:
                    kw["cache_dir"] = cache
                try:
                    print(f"[bcss] load_dataset({ds_id!r}) cache={cache or 'default'}")
                    ds = load_dataset(ds_id, **kw)
                    if not hasattr(ds, "features") and hasattr(ds, "keys"):
                        split = "train" if "train" in ds else list(ds.keys())[0]
                        ds = ds[split]
                    print(f"[bcss] OK {ds_id} | n={len(ds)}")
                    return ds, ds_id
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    print(f"[bcss] falhou {ds_id}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Não carregou BCSS do HuggingFace. Ponha tumor.ext_root no YAML "
        f"(pastas tumor/ e nao_tumor/). Último erro: {last}"
    )


def _from_ext_root(ext_root: Path, dest_root: Path, tile: int, quality: int) -> list[dict]:
    mapping = {"tumor": "tumor", "nao_tumor": "nao_tumor", "non_tumor": "nao_tumor", "normal": "nao_tumor"}
    rows = []
    found = False
    for child in sorted(ext_root.iterdir()):
        if not child.is_dir():
            continue
        key = mapping.get(child.name.strip().lower())
        if key is None:
            continue
        found = True
        n = 0
        for img in child.rglob("*"):
            if not img.is_file() or img.suffix.lower() not in _IMG_EXTS:
                continue
            rel = img.relative_to(child)
            pat = f"EXT_{key}_{rel.parts[0] if len(rel.parts) > 1 else img.stem}"
            dest = dest_root / key / f"{pat}__{img.stem}.jpg"
            if not dest.is_file():
                im = Image.open(img).convert("RGB").resize((tile, tile), _resample("BILINEAR"))
                _save_jpeg(np.asarray(im, dtype=np.uint8), dest, quality)
            rows.append(
                {
                    "path": str(dest.resolve()),
                    "label": key,
                    "label_idx": 1 if key == "tumor" else 0,
                    "patient_id": pat,
                    "image_id": img.stem,
                    "source": "ext_root",
                }
            )
            n += 1
        print(f"[bcss] EXT_ROOT {child.name} → {key}: {n} tiles")
    if not found:
        raise FileNotFoundError(f"ext_root sem pastas tumor/ e nao_tumor/: {ext_root}")
    return rows


def _from_hf(cfg: Cfg, dest_root: Path) -> tuple[list[dict], dict]:
    t = _tcfg(cfg)
    tile = int(t.get("tile") or (cfg.get("data") or {}).get("image_size") or 224)
    stride = int(t.get("stride") or 112)
    quality = int(t.get("jpeg_quality") or 95)
    min_purity = float(t.get("tumor_min_purity") or 0.70)
    max_neg = float(t.get("tumor_max_frac_for_neg") or 0.15)
    valid_min = float(t.get("valid_min_frac") or 0.80)
    max_rois = t.get("max_rois")
    prefixes = exclude_prefixes(cfg)

    ds, ds_id = _load_hf_bcss(cfg)
    n_roi = len(ds)
    if max_rois is not None:
        n_roi = min(n_roi, int(max_rois))

    skipped_cohort = skipped_no_mask = n_windows = n_mixed = 0
    rows: list[dict] = []
    for i in progress(range(n_roi), desc="03 — BCSS ROIs", leave=True):
        row = ds[i]
        image_id = str(row.get("image_id") or row.get("id") or f"roi_{i}")
        patient = _patient_of(row, image_id)
        if is_excluded(patient, image_id, prefixes):
            skipped_cohort += 1
            continue
        img_obj = next((row[k] for k in ("image", "rgb", "img") if k in row and row[k] is not None), None)
        mask_obj = next(
            (row[k] for k in ("mask", "annotation", "segmentation") if k in row and row[k] is not None),
            None,
        )
        if img_obj is None or mask_obj is None:
            skipped_no_mask += 1
            continue
        rgb = _as_rgb(img_obj)
        mask = _as_mask(mask_obj)
        if mask.shape[:2] != rgb.shape[:2]:
            mask_im = Image.fromarray(mask.astype(np.uint8)).resize(
                (rgb.shape[1], rgb.shape[0]), _resample("NEAREST")
            )
            mask = np.asarray(mask_im, dtype=np.int32)
        h, w = mask.shape[:2]
        if h >= tile and w >= tile:
            for y in range(0, h - tile + 1, stride):
                for x in range(0, w - tile + 1, stride):
                    n_windows += 1
                    patch_m = mask[y : y + tile, x : x + tile]
                    valid = ~np.isin(patch_m, list(IGNORE_CODES))
                    valid_frac = float(valid.mean())
                    if valid_frac < valid_min:
                        continue
                    vals = patch_m[valid]
                    tumor_frac = float(np.isin(vals, list(TUMOR_CODES)).mean()) if vals.size else 0.0
                    if tumor_frac >= min_purity:
                        lab = "tumor"
                    elif tumor_frac < max_neg:
                        lab = "nao_tumor"
                    else:
                        n_mixed += 1
                        continue
                    dest = dest_root / lab / f"{patient}__{image_id}__{y}_{x}.jpg"
                    if not dest.is_file():
                        _save_jpeg(rgb[y : y + tile, x : x + tile], dest, quality)
                    rows.append(
                        {
                            "path": str(dest.resolve()),
                            "label": lab,
                            "label_idx": 1 if lab == "tumor" else 0,
                            "patient_id": patient,
                            "image_id": image_id,
                            "y": y,
                            "x": x,
                            "tumor_frac": round(tumor_frac, 4),
                            "valid_frac": round(valid_frac, 4),
                            "source": ds_id,
                        }
                    )
        del rgb, mask, row, img_obj, mask_obj
        if (i + 1) % 10 == 0:
            gc.collect()
    del ds
    gc.collect()
    meta = {
        "hf_id": ds_id,
        "n_roi_seen": n_roi,
        "skipped_cohort": skipped_cohort,
        "exclude_prefixes": prefixes,
        "skipped_no_mask": skipped_no_mask,
        "n_windows": n_windows,
        "n_mixed": n_mixed,
        "n_kept": len(rows),
    }
    return rows, meta


def extract_bcss(cfg: Cfg, *, force: bool = False) -> pd.DataFrame:
    """Gera results/cascata/ext_bcss_tiles/ + manifest.csv."""
    t = _tcfg(cfg)
    dest_root = bcss_dir(cfg)
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "tumor").mkdir(exist_ok=True)
    (dest_root / "nao_tumor").mkdir(exist_ok=True)
    manifest = dest_root / "manifest.csv"
    done = dest_root / "_extract_done.json"
    seed = int(cfg.get("seed") or 42)

    if manifest.is_file() and done.is_file() and not force and not bool(t.get("force_extract")):
        df = pd.read_csv(manifest)
        print(f"[bcss] extração já feita ({len(df)} tiles)")
        print(df["label"].value_counts().to_string())
        return df

    ext = t.get("ext_root")
    meta: dict[str, Any] = {}
    if ext:
        rows = _from_ext_root(Path(str(ext)), dest_root, int(t.get("tile") or 224), int(t.get("jpeg_quality") or 95))
        meta["source"] = "ext_root"
        meta["exclude_prefixes"] = exclude_prefixes(cfg)
    else:
        rows, meta = _from_hf(cfg, dest_root)

    rows = _cap_per_class(rows, t.get("max_tiles_per_class"), seed)
    if not rows:
        raise RuntimeError("Nenhum tile BCSS extraído. Confira HuggingFace / tumor.ext_root / limiares.")

    pat_lab: dict[str, list[int]] = {}
    for r in rows:
        pat_lab.setdefault(r["patient_id"], []).append(int(r["label_idx"]))
    pat_maj = {p: int(Counter(v).most_common(1)[0][0]) for p, v in pat_lab.items()}
    tr, va, te = patient_split(pat_maj, seed=seed)
    for r in rows:
        p = r["patient_id"]
        r["split"] = "train" if p in tr else ("val" if p in va else "test")

    df = pd.DataFrame(rows)
    df.to_csv(manifest, index=False, encoding="utf-8-sig")
    meta.update(
        {
            "n_tiles": int(len(df)),
            "n_patients": int(df["patient_id"].nunique()),
            "n_train_pat": len(tr),
            "n_val_pat": len(va),
            "n_test_pat": len(te),
            "counts": df["label"].value_counts().to_dict(),
            "split_counts": df["split"].value_counts().to_dict(),
            "seed": seed,
        }
    )
    done.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("=" * 64)
    print("BCSS EXTRAÇÃO (filtro tumoral)")
    print(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("=" * 64)
    return df


class _TileDS(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = list(paths)
        self.labels = [int(x) for x in labels]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


def _tf(train: bool, size: int):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(int(size), scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.15, 0.15, 0.10, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((int(size), int(size))),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _build_resnet18_pretrained(device: torch.device) -> nn.Module:
    weights = getattr(models, "ResNet18_Weights", None)
    w = weights.IMAGENET1K_V1 if weights is not None else None
    try:
        m = models.resnet18(weights=w) if w is not None else models.resnet18(pretrained=True)
    except TypeError:
        m = models.resnet18(pretrained=True)
    m.fc = nn.Linear(int(m.fc.in_features), 2)
    return m.to(device)


def _pick_batch(model, device, start: int, size: int, amp_on: bool) -> int:
    if device.type != "cuda":
        return min(int(start), 16)
    model.eval()
    for bs in [int(start), 48, 32, 16, 8]:
        try:
            x = torch.randn(bs, 3, int(size), int(size), device=device)
            with torch.no_grad():
                with amp_ctx(device, amp_on):
                    _ = model(x)
            del x
            torch.cuda.empty_cache()
            print(f"[bcss] batch treino={bs}")
            model.train()
            return bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[bcss] OOM em batch={bs}, tentando menor")
    model.train()
    return 8


def _make_loader(df, split, tfm, bs, workers, shuffle, *, pin_memory: bool):
    sub = df.loc[df["split"].astype(str) == split].reset_index(drop=True)
    ds = _TileDS(sub["path"].tolist(), sub["label_idx"].tolist(), tfm)
    kw: dict[str, Any] = dict(
        batch_size=int(bs),
        num_workers=int(workers),
        pin_memory=bool(pin_memory),
        shuffle=bool(shuffle),
    )
    if workers > 0:
        kw["persistent_workers"] = False
        kw["prefetch_factor"] = 2
    try:
        return DataLoader(ds, **kw), sub
    except Exception as exc:
        if workers > 0:
            print(f"[bcss] DataLoader workers={workers} falhou ({exc}); retry 0")
            kw["num_workers"] = 0
            kw.pop("prefetch_factor", None)
            kw.pop("persistent_workers", None)
            return DataLoader(ds, **kw), sub
        raise


@torch.no_grad()
def _predict(model, loader, device, amp_on: bool):
    model.eval()
    ys, ps = [], []
    for xb, yb in progress(loader, desc="03 — eval filtro", leave=False):
        xb = xb.to(device, non_blocking=True)
        with amp_ctx(device, amp_on):
            logits = model(xb)
            prob = torch.softmax(logits.float(), dim=1)[:, 1]
        ys.append(yb.numpy())
        ps.append(prob.detach().cpu().numpy())
    y = np.concatenate(ys) if ys else np.zeros((0,), dtype=np.int64)
    p = np.concatenate(ps) if ps else np.zeros((0,), dtype=np.float32)
    return y, p


def _metrics(y, p, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= float(thr)).astype(int)
    out = {
        "n": int(len(y)),
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(y) else None,
        "f1": float(f1_score(y, pred, zero_division=0)) if len(y) else None,
        "roc_auc": None,
        "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist() if len(y) else [[0, 0], [0, 0]],
    }
    if len(y) and len(np.unique(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, p))
    return out


def _save_train_figures(history: list, test_m: dict, fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    hist_csv = fig_dir / "resnet18_history.csv"
    pd.DataFrame(history).to_csv(hist_csv, index=False, encoding="utf-8-sig")
    out = {"history_csv": str(hist_csv)}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ep = [h["epoch"] for h in history]
        ax[0].plot(ep, [h["train_loss"] for h in history], marker="o")
        ax[0].set_title("train loss")
        ax[1].plot(ep, [h["val_auc"] if h["val_auc"] is not None else np.nan for h in history], marker="o")
        ax[1].set_title("val AUC")
        for a in ax:
            a.set_xlabel("época")
            a.grid(True, alpha=0.3)
        fig.tight_layout()
        curves = fig_dir / "resnet18_curves.png"
        fig.savefig(curves, dpi=120)
        plt.close(fig)
        out["curves_path"] = str(curves)

        cm = np.array(test_m["cm"])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], FILTER_CLASSES)
        ax.set_yticks([0, 1], FILTER_CLASSES)
        ax.set_xlabel("pred")
        ax.set_ylabel("real")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        cm_path = fig_dir / "resnet18_cm_test.png"
        fig.savefig(cm_path, dpi=120)
        plt.close(fig)
        out["cm_path"] = str(cm_path)
    except Exception as exc:
        print(f"[bcss] plot falhou: {exc}")
    return out


def train_tumor_filter(cfg: Cfg, df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    """Treina ResNet-18 tumor vs não-tumor e grava ckpt + Youden."""
    apply_seed(cfg)
    apply_torch_runtime(cfg)
    t = _tcfg(cfg)
    dest_root = bcss_dir(cfg)
    if df is None:
        df = pd.read_csv(dest_root / "manifest.csv")
    print(f"[bcss] treino | {len(df)} tiles")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))

    device = get_device()
    amp_on = bool((cfg.get("data") or {}).get("amp", True))
    size = int(t.get("tile") or (cfg.get("data") or {}).get("image_size") or 224)
    start_bs = int(t.get("train_batch_size") or 64)
    workers = int(t.get("train_num_workers", (cfg.get("data") or {}).get("num_workers") or 0) or 0)
    print(f"[bcss] workers={workers} (0 = sem spawn; TEMP fica no D:)")
    pin = bool((cfg.get("data") or {}).get("pin_memory", device.type == "cuda"))
    epochs = int(t.get("epochs") or 12)
    patience = int(t.get("early_stop_patience") or 4)
    lr = float(t.get("lr") or 3e-4)
    wd = float(t.get("weight_decay") or 1e-4)
    bb_scale = float(t.get("backbone_lr_scale") or 0.1)

    model = _build_resnet18_pretrained(device)
    bs = _pick_batch(model, device, start_bs, size, amp_on)
    scaler = make_scaler(device, amp_on)

    train_loader, train_df = _make_loader(df, "train", _tf(True, size), bs, workers, True, pin_memory=pin)
    val_loader, _val_df = _make_loader(df, "val", _tf(False, size), bs, workers, False, pin_memory=pin)
    test_loader, _test_df = _make_loader(df, "test", _tf(False, size), bs, workers, False, pin_memory=pin)

    y_tr = train_df["label_idx"].astype(int).to_numpy()
    counts = np.bincount(y_tr, minlength=2).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = torch.tensor((counts.sum() / (2.0 * counts)), dtype=torch.float32, device=device)
    print(f"[bcss] class_weights nao_tumor/tumor = {w.tolist()} | n={counts.tolist()}")
    crit = nn.CrossEntropyLoss(weight=w)

    backbone, head = [], []
    for n, p in model.named_parameters():
        (head if n.startswith("fc.") else backbone).append(p)
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": lr * bb_scale}, {"params": head, "lr": lr}],
        weight_decay=wd,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    ckpt = ckpt_path(cfg)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_auc = -1.0
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, n_seen = 0.0, 0
        for xb, yb in progress(train_loader, desc=f"03 — filtro época {epoch}/{epochs}", leave=False):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp_ctx(device, amp_on):
                loss = crit(model(xb), yb)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            run_loss += float(loss.item()) * int(yb.size(0))
            n_seen += int(yb.size(0))
        sch.step()
        yv, pv = _predict(model, val_loader, device, amp_on)
        va = _metrics(yv, pv, 0.5)
        row = {
            "epoch": epoch,
            "train_loss": run_loss / max(1, n_seen),
            "val_auc": va["roc_auc"],
            "val_acc": va["accuracy"],
            "val_f1": va["f1"],
        }
        history.append(row)
        auc = row["val_auc"] if row["val_auc"] is not None else -1.0
        print(
            f"[bcss] época {epoch:02d}  loss={row['train_loss']:.4f}  "
            f"val_auc={auc:.4f}  val_acc={row['val_acc']:.4f}  val_f1={row['val_f1']:.4f}"
        )
        if auc > best_auc + 1e-4:
            best_auc = auc
            best_epoch = epoch
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "state_dict": best_state, "val_auc": best_auc}, ckpt)
        else:
            stale += 1
            if stale >= patience:
                print(f"[bcss] early stop na época {epoch} (melhor={best_epoch}, auc={best_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    yv, pv = _predict(model, val_loader, device, amp_on)
    thr = youden_threshold(yv, pv, fallback=float(t.get("prob_floor") or 0.50))
    val_m = _metrics(yv, pv, thr)
    yt, pt = _predict(model, test_loader, device, amp_on)
    test_m = _metrics(yt, pt, thr)

    fig_dir = project_root() / "results" / "cascata" / "figuras"
    figs = _save_train_figures(history, test_m, fig_dir)
    pack = {
        "threshold": thr,
        "youden_source": "val",
        "best_epoch": best_epoch,
        "best_val_auc_at_05": best_auc,
        "val": val_m,
        "test": test_m,
        "history": history,
        "batch_size": bs,
        "image_size": size,
        "class_names": FILTER_CLASSES,
        "ckpt": str(ckpt),
        "exclude_prefixes": exclude_prefixes(cfg),
        "seed": int(cfg.get("seed") or 42),
        "trained_in_project": True,
        **figs,
    }
    dest_thr = threshold_path(cfg)
    dest_thr.parent.mkdir(parents=True, exist_ok=True)
    dest_thr.write_text(json.dumps(pack, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print("=" * 64)
    print("RESNET-18 FILTRO (BCSS, neste projeto)")
    print(f"  best_epoch={best_epoch}  val_auc@0.5={best_auc:.4f}")
    print(f"  Youden thr={thr:.4f}")
    print(f"  exclusão   : {', '.join(exclude_prefixes(cfg))}")
    print(f"  ckpt       : {ckpt}")
    print("=" * 64)
    del train_loader, val_loader, test_loader, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pack


def ensure_tumor_checkpoint(cfg: Cfg, *, force_train: bool = False) -> dict[str, Any]:
    """Garante ckpt + threshold.json. Treina se faltarem."""
    ckpt = ckpt_path(cfg)
    thr_p = threshold_path(cfg)
    t = _tcfg(cfg)
    train_if_missing = bool(t.get("train_if_missing", True))

    if ckpt.is_file() and thr_p.is_file() and not force_train:
        data = json.loads(thr_p.read_text(encoding="utf-8"))
        thr = float(data.get("threshold") or data.get("val", {}).get("threshold") or 0.5)
        print(f"[bcss] reusando filtro {ckpt.name} (Youden {thr:.4f})")
        data.setdefault("ckpt", str(ckpt))
        data["threshold"] = thr
        data["reused"] = True
        return data

    if not train_if_missing:
        raise FileNotFoundError(
            f"ckpt do filtro ausente: {ckpt}. Ponha tumor.train_if_missing: true "
            "ou copie resnet18_tumor.pt + threshold.json para results/cascata/checkpoints/."
        )

    print("[bcss] checkpoint ausente — a extrair BCSS e treinar o ResNet-18 neste projeto")
    df = extract_bcss(cfg, force=bool(t.get("force_extract")))
    return train_tumor_filter(cfg, df)
