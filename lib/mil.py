"""Etapa 09 — apêndice MIL: Phikon CLS congelado + gated attention (Ilse).

Não substitui as 4 CNNs nem TABELA_OFICIAL_PACIENTE.csv.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from lib.aggregate import always_luma, patient_metrics, save_confusion_fig
from lib.common import apply_seed, apply_torch_runtime, progress, project_root
from lib.datasets import IMAGENET_MEAN, IMAGENET_STD, load_qc_manifest, load_universe, subset_split, tumor_manifest_path
from lib.engine import EpochEarlyStop, get_device
from lib.metrics import accuracy, macro_f1, per_class_f1
from lib.split import apply_fold, assert_patient_exclusive_splits, load_folds, n_folds_available
from lib.train_probe import PhikonProbe, assert_frozen

Cfg = dict[str, Any]


def _mil_cfg(cfg: Cfg) -> dict:
    return dict(cfg.get("mil") or {})


def _universe_key(raw: str) -> str:
    u = str(raw or "f5").strip().lower()
    for suffix in ("_phikon_uni", "_uni"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
            break
    if u in {"f5", "tumor_f5", "a"}:
        return "f5"
    if u in {"qc", "b"}:
        return "qc"
    raise ValueError(f"mil.universe inválido: {raw!r} (use f5 ou qc)")


def cache_dir_for(universe: str, cfg: Optional[Cfg] = None) -> Path:
    key = _universe_key(universe)
    enc = "phikon"
    if cfg is not None:
        enc = str((cfg.get("mil") or {}).get("encoder") or "phikon").strip().lower()
    name = key if enc in ("", "phikon") else f"{key}_{enc}"
    d = project_root() / "results" / "mil" / "cache" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(cache_dir: Path, patient_id: str) -> Path:
    safe = str(patient_id).replace("/", "_").replace("\\", "_")
    return Path(cache_dir) / f"{safe}.npz"


def load_tiles(cfg: Cfg, universe: str) -> pd.DataFrame:
    key = _universe_key(universe)
    if key == "f5":
        df = load_universe(cfg)
    else:
        df = load_qc_manifest(cfg)
        if "split" not in df.columns:
            from lib.datasets import load_holdout
            from lib.split import apply_holdout

            df = apply_holdout(df, load_holdout(cfg))
    assert_patient_exclusive_splits(df)
    return df


def _patients_frame(tiles: pd.DataFrame, class_names: Sequence[str] | None = None) -> pd.DataFrame:
    cols = [c for c in ("patient_id", "label", "label_idx", "split") if c in tiles.columns]
    uniq = tiles.drop_duplicates("patient_id")[cols].copy()
    if "label_idx" not in uniq.columns:
        raise KeyError("tiles sem label_idx — rode os notebooks 01–03.")
    uniq["label_idx"] = uniq["label_idx"].astype(int)
    names = list(class_names or [])
    if "label" not in uniq.columns:
        uniq["label"] = uniq["label_idx"].map(lambda i: names[int(i)] if 0 <= int(i) < len(names) else str(i))
    if "split" not in uniq.columns:
        uniq["split"] = "train"
    return uniq


# -----------------------------------------------------------------------------
# Modelo
# -----------------------------------------------------------------------------


class GatedAttentionMIL(nn.Module):
    """Bag de tiles → pooling por atenção → logits PAM50. Encoder fora deste módulo."""

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 5,
        dropout: float = 0.25,
        gated: bool = True,
        embed_dropout: float = 0.5,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.gated = bool(gated)
        self.embed_drop = nn.Dropout(float(embed_dropout))
        self.V = nn.Linear(self.embed_dim, self.hidden_dim)
        if self.gated:
            self.U = nn.Linear(self.embed_dim, self.hidden_dim)
        self.w = nn.Linear(self.hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(self.embed_dim, int(num_classes)),
        )

    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if embeddings.dim() == 2:
            embeddings = embeddings.unsqueeze(0)
        if embeddings.dim() != 3:
            raise ValueError(f"embeddings [B,N,D] ou [N,D]; got {tuple(embeddings.shape)}")
        embeddings = self.embed_drop(embeddings)
        h = torch.tanh(self.V(embeddings))
        if self.gated:
            h = h * torch.sigmoid(self.U(embeddings))
        scores = self.w(h)
        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            scores = scores.masked_fill(~mask.unsqueeze(-1), -1e9)
        attn = torch.softmax(scores, dim=1)
        bag = torch.sum(attn * embeddings, dim=1)
        logits = self.classifier(bag)
        return logits, attn.squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = float(gamma)
        self.has_weight = weight is not None
        if self.has_weight:
            self.register_buffer("_w", weight.detach().clone())

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w = self._w.to(device=logits.device, dtype=logits.dtype) if self.has_weight else None
        ce = F.cross_entropy(logits, target, weight=w, reduction="none")
        pt = torch.exp(-ce).clamp(min=1e-8, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def patient_class_weights(labels: Sequence[int], num_classes: int, power: float = 1.0) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=int(num_classes)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (counts.sum() / (len(counts) * counts)) ** float(power)
    return torch.tensor(w, dtype=torch.float32)


def patient_oversample_sampler(labels: Sequence[int], num_classes: int) -> WeightedRandomSampler:
    y = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=int(num_classes)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (1.0 / counts)[y]
    return WeightedRandomSampler(weights=torch.tensor(w, dtype=torch.double), num_samples=len(y), replacement=True)


def make_criterion(
    *,
    loss: str,
    labels: Sequence[int],
    num_classes: int,
    use_class_weights: bool,
    focal_gamma: float = 2.0,
    tau: float = 1.0,
    device: torch.device,
) -> nn.Module:
    name = str(loss or "ce").lower()
    if name == "logit_adjust":
        from lib.engine import LogitAdjustLoss, patient_prior

        return LogitAdjustLoss(patient_prior(labels, num_classes).to(device), tau=float(tau))
    weight = None
    if use_class_weights and len(labels):
        weight = patient_class_weights(labels, num_classes).to(device)
    if name == "focal":
        return FocalLoss(gamma=focal_gamma, weight=weight)
    if weight is not None:
        return nn.CrossEntropyLoss(weight=weight)
    return nn.CrossEntropyLoss()


# -----------------------------------------------------------------------------
# Dataset (bags no cache)
# -----------------------------------------------------------------------------


class EmbeddingBagDataset(Dataset):
    def __init__(
        self,
        patients: pd.DataFrame,
        cache_dir: Path,
        *,
        max_tiles: int = 512,
        sample: bool = True,
        seed: int = 42,
        l2norm: bool = True,
        resample_per_epoch: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.max_tiles = int(max_tiles)
        self.sample = bool(sample)
        self.seed = int(seed)
        self.l2norm = bool(l2norm)
        self.resample_per_epoch = bool(resample_per_epoch)
        self.epoch = 0
        uniq = patients.drop_duplicates("patient_id").copy()
        self.ids = uniq["patient_id"].astype(str).tolist()
        self.labels = uniq["label_idx"].astype(int).tolist()
        missing = [p for p in self.ids if not cache_path(self.cache_dir, p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Cache MIL ausente para {len(missing)} pacientes (ex. {missing[:3]}). Rode o notebook 09."
            )

    def __len__(self) -> int:
        return len(self.ids)

    def patient_labels(self) -> list[int]:
        return list(self.labels)

    def set_epoch(self, epoch: int) -> None:
        """Muda a semente de amostragem dos tiles a cada época (item 16).

        Um paciente com 4 000 tiles cabe em 512 por bag. Congelar quais 512
        entram descarta 87% do material dele durante todo o treino; reamostrar
        por época é regularização gratuita e é o padrão em ABMIL. A semente
        continua determinística — muda com a época, não com o relógio.
        """
        self.epoch = int(epoch) if self.resample_per_epoch else 0

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pid = self.ids[idx]
        blob = np.load(cache_path(self.cache_dir, pid), allow_pickle=True)
        h = np.asarray(blob["embeddings"], dtype=np.float32)
        if h.ndim != 2:
            raise ValueError(f"{pid}: embeddings {h.shape}")
        n = int(h.shape[0])
        if n == 0:
            h = np.zeros((1, h.shape[1] if h.shape[-1] else 768), dtype=np.float32)
            n = 1
        rng = np.random.default_rng(self.seed + idx * 9973 + self.epoch * 1_000_003)
        if self.sample and n > self.max_tiles:
            take = rng.choice(n, size=self.max_tiles, replace=False)
            h = h[np.sort(take)]
        elif n > self.max_tiles:
            h = h[: self.max_tiles]
        t = torch.from_numpy(np.ascontiguousarray(h))
        if self.l2norm:
            t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return {"embeddings": t, "label": int(self.labels[idx]), "patient_id": pid, "n_tiles": int(t.shape[0])}


def mil_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    d = int(batch[0]["embeddings"].shape[-1])
    ns = [int(b["embeddings"].shape[0]) for b in batch]
    nmax = max(ns)
    bsz = len(batch)
    h = torch.zeros(bsz, nmax, d, dtype=torch.float32)
    mask = torch.zeros(bsz, nmax, dtype=torch.bool)
    for i, item in enumerate(batch):
        n = int(item["embeddings"].shape[0])
        h[i, :n] = item["embeddings"]
        mask[i, :n] = True
    return {
        "embeddings": h,
        "mask": mask,
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "patient_id": [b["patient_id"] for b in batch],
        "n_tiles": ns,
    }


# -----------------------------------------------------------------------------
# Cache CLS
# -----------------------------------------------------------------------------


class _TileEncodeDataset(Dataset):
    def __init__(self, paths: Sequence[str], size: int = 224):
        from torchvision import transforms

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
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        return self.tf(img), i


@torch.no_grad()
def encode_paths(
    encoder: nn.Module,
    paths: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 8,
    image_size: int = 224,
    amp: bool = True,
    num_workers: int = 0,
) -> np.ndarray:
    ds = _TileEncodeDataset(paths, size=image_size)
    kw: dict[str, Any] = {"batch_size": int(batch_size), "shuffle": False, "num_workers": max(0, int(num_workers))}
    if kw["num_workers"] > 0:
        kw["persistent_workers"] = False
    loader = DataLoader(ds, **kw)
    dim = int(getattr(getattr(encoder, "probe", None), "hidden", 0) or 768)
    out = np.zeros((len(paths), dim), dtype=np.float16)
    use_amp = bool(amp) and device.type == "cuda"
    for xb, ix in loader:
        xb = xb.to(device, non_blocking=True)
        if use_amp:
            with torch.autocast(device_type="cuda", enabled=True):
                z = encoder(xb)
        else:
            z = encoder(xb)
        arr = z.float().cpu().numpy().astype(np.float16)
        if arr.shape[1] != out.shape[1]:
            out = np.zeros((len(paths), arr.shape[1]), dtype=np.float16)
        out[ix.numpy()] = arr
    return out


class _ClsEncoder(nn.Module):
    def __init__(self, probe: PhikonProbe):
        super().__init__()
        self.probe = probe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.probe.encode_cls(x)


def load_phikon_encoder(cfg: Cfg, device: torch.device, *, tiny: bool = False) -> nn.Module:
    ph = cfg.get("phikon") or {}
    probe = PhikonProbe(
        int(cfg.get("num_classes") or 5),
        hf_id=str(ph.get("hf_id") or "owkin/phikon"),
        freeze=True,
        tiny=tiny,
    ).to(device)
    probe.eval()
    assert_frozen(probe)
    return _ClsEncoder(probe).to(device).eval()


def load_uni_encoder(cfg: Cfg, device: torch.device, *, tiny: bool = False) -> nn.Module:
    from lib.train_probe import FrozenEncoderProbe, assert_frozen

    uni = cfg.get("uni") or {}
    probe = FrozenEncoderProbe(
        int(cfg.get("num_classes") or 5),
        section="uni",
        hf_id=str(uni.get("hf_id") or "MahmoodLab/UNI"),
        freeze=True,
        tiny=tiny,
        pool="cls",
    ).to(device)
    probe.eval()
    assert_frozen(probe)
    return _ClsEncoder(probe).to(device).eval()


def _load_mil_encoder(cfg: Cfg, name: str, device: torch.device, *, tiny: bool = False) -> nn.Module:
    key = str(name or "phikon").strip().lower()
    if key == "uni":
        return load_uni_encoder(cfg, device, tiny=tiny)
    return load_phikon_encoder(cfg, device, tiny=tiny)


def _stat_token(path: Path) -> str:
    if not path.is_file():
        return f"{path.name}:missing"
    st = path.stat()
    return f"{path.name}:{st.st_mtime_ns}:{st.st_size}"


def cache_metrics_tag(cfg: Cfg, universe: str) -> str:
    mil = _mil_cfg(cfg)
    ph = cfg.get("phikon") or {}
    key = _universe_key(universe)
    man = tumor_manifest_path(cfg) if key == "f5" else project_root() / "results" / "manifests" / "tiles_manifest_qc.csv"
    payload = {
        "v": 1,
        "universe": key,
        "manifest": _stat_token(man),
        "hf_id": str(ph.get("hf_id") or "owkin/phikon"),
        "image_size": int((cfg.get("data") or {}).get("image_size") or 224),
        "embed_dim": int(mil.get("embed_dim") or 768),
        "token": str(mil.get("token") or "cls"),
    }
    enc = str(mil.get("encoder") or "phikon").strip().lower()
    if enc not in ("", "phikon"):
        payload["encoder"] = enc
        payload["uni_hf_id"] = str((cfg.get("uni") or {}).get("hf_id") or "MahmoodLab/UNI")
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def train_metrics_tag(cfg: Cfg, universe: str) -> str:
    mil = _mil_cfg(cfg)
    payload = {
        "cache": cache_metrics_tag(cfg, universe),
        "epochs": int(mil.get("epochs") or 40),
        "lr": float(mil.get("lr") or 1e-3),
        "hidden_dim": int(mil.get("hidden_dim") or 256),
        "dropout": float(mil.get("dropout") or 0.25),
        "max_tiles": int(mil.get("max_tiles_per_patient") or 512),
        "max_tiles_train": int(mil.get("max_tiles_per_patient_train") or mil.get("max_tiles_per_patient") or 512),
        "embed_dropout": float(mil.get("embed_dropout") or 0.0),
        "loss": str(mil.get("loss") or "ce"),
        "attention": str(mil.get("attention") or "gated"),
        "l2norm": bool(mil.get("l2norm", True)),
        "oversample": bool(mil.get("oversample_patients", True)),
        "use_class_weights": bool(mil.get("use_class_weights", True)),
        "resample_per_epoch": bool(mil.get("resample_tiles_per_epoch", True)),
        "n_folds": int(mil.get("n_folds") or 5),
        "seed": int(cfg.get("seed") or 42),
        "es": mil.get("early_stopping") or {},
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _encode_concat(
    tiles: pd.DataFrame,
    cache_dir: Path,
    cfg: Cfg,
    *,
    device: torch.device,
    tiny: bool,
    force: bool,
) -> tuple[int, int]:
    """Codifica Phikon, liberta a GPU, codifica a UNI e concatena em float16."""
    mil = _mil_cfg(cfg)
    data = cfg.get("data") or {}
    size = int(data.get("image_size") or 224)
    amp = bool(data.get("amp", True)) and device.type == "cuda"
    nw = int(data.get("num_workers") or 0)
    groups = list(tiles.groupby("patient_id", sort=True))
    for name in ("phikon", "uni"):
        encoder = _load_mil_encoder(cfg, name, device, tiny=tiny)
        if name == "uni":
            bs = int((cfg.get("uni") or {}).get("batch_size") or mil.get("tile_batch_size") or 4)
        else:
            bs = int(mil.get("tile_batch_size") or (cfg.get("phikon") or {}).get("batch_size") or 8)
        for pid, g in progress(groups, desc=f"09 — embed {name}", leave=True):
            dest = cache_path(cache_dir, str(pid))
            part = dest.with_suffix(f".{name}.npy")
            if (dest.is_file() or part.is_file()) and not force:
                continue
            paths = g["path"].astype(str).tolist()
            emb = encode_paths(
                encoder, paths, device, batch_size=bs, image_size=size, amp=amp, num_workers=nw
            )
            np.save(part, emb)
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
    n_ok = 0
    n_skip = 0
    for pid, g in groups:
        dest = cache_path(cache_dir, str(pid))
        if dest.is_file() and not force:
            n_skip += 1
            continue
        left = np.load(dest.with_suffix(".phikon.npy"))
        right = np.load(dest.with_suffix(".uni.npy"))
        if len(left) != len(right):
            raise RuntimeError(f"{pid}: Phikon tem {len(left)} tiles e UNI tem {len(right)}.")
        label = int(g["label_idx"].iloc[0])
        paths = g["path"].astype(str).tolist()
        np.savez_compressed(
            dest,
            embeddings=np.concatenate([left, right], axis=1).astype(np.float16),
            paths=np.asarray(paths, dtype=object),
            label_idx=np.int32(label),
            n=np.int32(len(paths)),
        )
        n_ok += 1
    return n_ok, n_skip


def encode_universe(
    tiles: pd.DataFrame,
    cache_dir: Path,
    cfg: Cfg,
    *,
    device: Optional[torch.device] = None,
    tiny: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    mil = _mil_cfg(cfg)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = device or get_device()
    data = cfg.get("data") or {}
    tag = cache_metrics_tag(cfg, cache_dir.name)
    man_path = cache_dir / "cache_manifest.json"
    pids = [str(p) for p in tiles["patient_id"].astype(str).unique()]
    have = all(cache_path(cache_dir, p).is_file() for p in pids)
    prev: dict[str, Any] = {}
    if man_path.is_file():
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    if have and not force and prev.get("metrics_tag") == tag and int(prev.get("n_patients") or 0) == len(pids):
        print(f"[09] reusando cache CLS em {cache_dir}")
        return {"cache_dir": str(cache_dir), "encoded": 0, "skipped": len(pids), "n_patients": len(pids), "reused": True}
    if prev.get("metrics_tag") and prev.get("metrics_tag") != tag:
        force = True

    encoder_name = str(mil.get("encoder") or "phikon").strip().lower()
    if encoder_name == "phikon_uni":
        n_ok, n_skip = _encode_concat(tiles, cache_dir, cfg, device=device, tiny=tiny, force=force)
        out = {
            "cache_dir": str(cache_dir),
            "encoded": n_ok,
            "skipped": n_skip,
            "n_patients": int(tiles["patient_id"].nunique()),
            "reused": False,
            "metrics_tag": tag,
            "encoder": encoder_name,
        }
        man_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out
    encoder = _load_mil_encoder(cfg, encoder_name, device, tiny=tiny)
    bs = int(mil.get("tile_batch_size") or (cfg.get(encoder_name) or cfg.get("phikon") or {}).get("batch_size") or 8)
    size = int(data.get("image_size") or 224)
    amp = bool(data.get("amp", True)) and device.type == "cuda"
    nw = int(data.get("num_workers") or 0)
    n_ok = 0
    n_skip = 0
    groups = list(tiles.groupby("patient_id", sort=True))
    for pid, g in progress(groups, desc=f"09 — embed {cache_dir.name}", leave=True):
        dest = cache_path(cache_dir, str(pid))
        if dest.is_file() and not force:
            n_skip += 1
            continue
        paths = g["path"].astype(str).tolist()
        emb = encode_paths(encoder, paths, device, batch_size=bs, image_size=size, amp=amp, num_workers=nw)
        label = int(g["label_idx"].iloc[0])
        np.savez_compressed(
            dest,
            embeddings=emb,
            paths=np.asarray(paths, dtype=object),
            label_idx=np.int32(label),
            n=np.int32(len(paths)),
        )
        n_ok += 1
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = {"cache_dir": str(cache_dir), "encoded": n_ok, "skipped": n_skip, "n_patients": len(groups), "reused": False, "metrics_tag": tag}
    man_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def write_synthetic_cache(tiles: pd.DataFrame, cache_dir: Path, dim: int = 32, seed: int = 0) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    for pid, g in tiles.groupby("patient_id"):
        n = max(1, int(len(g)))
        lab = int(g["label_idx"].iloc[0])
        base = rng.normal(0, 1, size=(n, dim)).astype(np.float32)
        base[:, lab % dim] += 1.5
        np.savez_compressed(
            cache_path(cache_dir, str(pid)),
            embeddings=base.astype(np.float16),
            paths=g["path"].astype(str).to_numpy() if "path" in g.columns else np.array([str(pid)] * n, dtype=object),
            label_idx=np.int32(lab),
            n=np.int32(n),
        )


# -----------------------------------------------------------------------------
# Treino
# -----------------------------------------------------------------------------


def _loader(
    ds: EmbeddingBagDataset, cfg: Cfg, *, train: bool, oversample: Optional[bool] = None
) -> DataLoader:
    mil = _mil_cfg(cfg)
    bs = int(mil.get("batch_size_patients") or 1)
    sampler = None
    shuffle = bool(train)
    if oversample is None:
        oversample = bool(mil.get("oversample_patients", True))
    if train and oversample:
        sampler = patient_oversample_sampler(ds.patient_labels(), int(cfg.get("num_classes") or 5))
        shuffle = False
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=0,
        collate_fn=mil_collate,
        drop_last=False,
    )


def _eval_loader(model, loader, device, n_classes: int) -> dict[str, Any]:
    model.eval()
    ys, ps, pids, probs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            h = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            logits, _ = model(h, mask)
            pr = torch.softmax(logits.float(), dim=1)
            pred = pr.argmax(dim=1)
            ys.extend(batch["label"].tolist())
            ps.extend(pred.cpu().tolist())
            pids.extend(batch["patient_id"])
            probs.append(pr.cpu().numpy())
    y_true = np.asarray(ys, dtype=int)
    y_pred = np.asarray(ps, dtype=int)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "patients": pids,
        "y_prob": np.concatenate(probs, axis=0) if probs else np.zeros((0, n_classes)),
        "acc": accuracy(y_true, y_pred),
        "f1": macro_f1(y_true, y_pred, n_classes),
    }


def _pred_df(ev: dict[str, Any], n_classes: int) -> pd.DataFrame:
    rows = {"patient_id": ev["patients"], "y_true": ev["y_true"], "y_pred": ev["y_pred"]}
    yp = ev["y_prob"]
    for c in range(n_classes):
        rows[f"y_prob_{c}"] = yp[:, c] if yp.size else []
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Item 16 — a dupla correção de desbalanceamento, medida em vez de assumida
# -----------------------------------------------------------------------------
# O default aplica peso de classe pelo inverso da frequência de pacientes E
# oversampling de pacientes raros. Isso foi intencional (prioridade 4 dos
# documentos antigos), mas empilhar as duas correções pode passar do ponto:
# com 13 Her2 num total de 192, o produto dos dois fatores chega a ~14×. A
# ablação treina as quatro combinações e mostra o efeito, em vez de deixar a
# escolha implícita. Sai quase de graça, porque o encoder Phikon está cacheado
# e só a atenção treina.
# -----------------------------------------------------------------------------

IMBALANCE_VARIANTS = (
    {"tag": "pesos+oversample", "use_class_weights": True, "oversample_patients": True},
    {"tag": "so_pesos", "use_class_weights": True, "oversample_patients": False},
    {"tag": "so_oversample", "use_class_weights": False, "oversample_patients": True},
    {"tag": "sem_correcao", "use_class_weights": False, "oversample_patients": False},
)


def train_mil_once(
    cfg: Cfg,
    tiles: pd.DataFrame,
    cache_dir: Path,
    out_dir: Path,
    *,
    device: torch.device,
    epochs: Optional[int] = None,
    run_name: str = "mil",
    use_class_weights: Optional[bool] = None,
    oversample: Optional[bool] = None,
) -> dict[str, Any]:
    mil = _mil_cfg(cfg)
    if use_class_weights is None:
        use_class_weights = bool(mil.get("use_class_weights", True))
    if oversample is None:
        oversample = bool(mil.get("oversample_patients", True))
    n_classes = int(cfg.get("num_classes") or 5)
    names = list(cfg.get("class_names") or [])
    seed = int(cfg.get("seed") or 42)
    ep = int(epochs if epochs is not None else mil.get("epochs") or 40)
    max_tiles = int(mil.get("max_tiles_per_patient") or 512)
    max_tiles_train = int(mil.get("max_tiles_per_patient_train") or max_tiles)
    hidden = int(mil.get("hidden_dim") or 256)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)

    train_p = _patients_frame(subset_split(tiles, "train") if "split" in tiles.columns else tiles, names)
    val_p = _patients_frame(subset_split(tiles, "val"), names) if "split" in tiles.columns else train_p
    test_p = _patients_frame(subset_split(tiles, "test"), names) if "split" in tiles.columns else train_p
    if train_p.empty or test_p.empty:
        raise RuntimeError(f"{run_name}: split vazio (train={len(train_p)} test={len(test_p)}).")

    l2 = bool(mil.get("l2norm", True))
    resample = bool(mil.get("resample_tiles_per_epoch", True))
    ds_tr = EmbeddingBagDataset(
        train_p,
        cache_dir,
        max_tiles=max_tiles_train,
        sample=True,
        seed=seed,
        l2norm=l2,
        resample_per_epoch=resample,
    )
    # Val e teste ficam determinísticos: sem amostragem e sem reamostrar por
    # época, senão a métrica de seleção do checkpoint mudaria de alvo.
    ds_va = EmbeddingBagDataset(val_p, cache_dir, max_tiles=max_tiles, sample=False, seed=seed + 1, l2norm=l2, resample_per_epoch=False)
    ds_te = EmbeddingBagDataset(test_p, cache_dir, max_tiles=max_tiles, sample=False, seed=seed + 2, l2norm=l2, resample_per_epoch=False)
    npz = next(iter(cache_dir.glob("*.npz")))
    embed_dim = int(np.asarray(np.load(npz, allow_pickle=True)["embeddings"]).shape[-1])

    model = GatedAttentionMIL(
        embed_dim=embed_dim,
        hidden_dim=min(hidden, embed_dim),
        num_classes=n_classes,
        dropout=float(mil.get("dropout") or 0.25),
        gated=str(mil.get("attention") or "gated") != "tanh",
        embed_dropout=float(mil.get("embed_dropout") or 0.5),
    ).to(device)
    crit = make_criterion(
        loss=str(mil.get("loss") or "ce"),
        labels=ds_tr.patient_labels(),
        num_classes=n_classes,
        use_class_weights=bool(use_class_weights),
        focal_gamma=float(mil.get("focal_gamma") or 2.0),
        tau=float(mil.get("logit_adjust_tau") or 1.0),
        device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(mil.get("lr") or 1e-3), weight_decay=float(mil.get("weight_decay") or 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep))
    es_cfg = mil.get("early_stopping") or {}
    stopper = None
    if bool(es_cfg.get("enabled", True)):
        stopper = EpochEarlyStop(
            patience=int(es_cfg.get("patience") or 10),
            min_delta=float(es_cfg.get("min_delta") or 1e-4),
            mode="max",
        )

    train_loader = _loader(ds_tr, cfg, train=True, oversample=bool(oversample))
    val_loader = _loader(ds_va, cfg, train=False)
    test_loader = _loader(ds_te, cfg, train=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_f1 = -1.0
    best_ep = 0
    history = {"train_loss": [], "val_f1_patient": [], "val_acc": []}

    for epoch in progress(range(1, ep + 1), desc=f"{run_name} épocas", leave=True):
        ds_tr.set_epoch(epoch)  # item 16: novos 512 tiles por bag a cada época
        model.train()
        losses = []
        for batch in train_loader:
            h = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            y = batch["label"].to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(h, mask)
            loss = crit(logits.float(), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        val = _eval_loader(model, val_loader, device, n_classes)
        history["train_loss"].append(float(np.mean(losses) if losses else 0.0))
        history["val_f1_patient"].append(float(val["f1"]))
        history["val_acc"].append(float(val["acc"]))
        if val["f1"] > best_f1:
            best_f1 = float(val["f1"])
            best_ep = int(epoch)
            torch.save({"model": model.state_dict(), "epoch": epoch, "f1": best_f1, "embed_dim": embed_dim, "mil": mil}, best_path)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stopper is not None and stopper.step(val["f1"]):
            print(f"[{run_name}] early stop época {epoch} (best={best_f1:.4f}@{best_ep})")
            break

    if best_path.is_file():
        blob = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])

    test = _eval_loader(model, test_loader, device, n_classes)
    pred = _pred_df(test, n_classes)
    pred_csv = out_dir / "predicoes_paciente_test.csv"
    pred.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    agg = pred.rename(columns={"y_pred": "y_pred_soft"})
    met = patient_metrics(agg, names, pred_col="y_pred_soft", seed=seed, n_boot=n_boot)
    result = {
        "run": run_name,
        "ok": True,
        "best_epoch": best_ep,
        "best_val_f1_patient": best_f1,
        "test_f1_patient": float(test["f1"]),
        "test_acc_patient": float(test["acc"]),
        "n_train": len(ds_tr),
        "n_val": len(ds_va),
        "n_test": len(ds_te),
        "per_class": per_class_f1(test["y_true"], test["y_pred"], names),
        "metrics_table": met,
        "pred_csv": str(pred_csv),
        "best_path": str(best_path),
        "use_class_weights": bool(use_class_weights),
        "oversample_patients": bool(oversample),
        "resample_tiles_per_epoch": bool(resample),
    }
    (out_dir / "metrics.json").write_text(json.dumps({k: v for k, v in result.items() if k != "metrics_table"}, indent=2, default=str), encoding="utf-8")
    return result


def _reuse_run(out_dir: Path, tag: str) -> Optional[dict[str, Any]]:
    summ = out_dir / "metrics.json"
    pred = out_dir / "predicoes_paciente_test.csv"
    best = out_dir / "best.pt"
    if not (summ.is_file() and pred.is_file() and best.is_file()):
        return None
    try:
        prev = json.loads(summ.read_text(encoding="utf-8"))
    except Exception:
        return None
    if prev.get("metrics_tag") != tag:
        return None
    prev["reused"] = True
    prev["pred_csv"] = str(pred)
    prev["best_path"] = str(best)
    return prev


def run_holdout(cfg: Cfg, tiles: pd.DataFrame, cache: Path, *, device, force: bool = False) -> dict[str, Any]:
    out = project_root() / "results" / "checkpoints" / "mil"
    tag = train_metrics_tag(cfg, cache.name)
    cm_path = out / "cm_paciente_mil.png"
    if not force:
        prev = _reuse_run(out, tag)
        if prev is not None:
            if cm_path.is_file():
                prev["confusion_path"] = str(cm_path)
            print("[09] reusando hold-out MIL")
            return prev
    res = train_mil_once(cfg, tiles, cache, out, device=device, run_name="holdout")
    names = list(cfg.get("class_names") or [])
    pred = pd.read_csv(res["pred_csv"])
    fig = save_confusion_fig(
        pred.rename(columns={"y_pred": "y_pred_soft"}),
        names,
        cm_path,
        "MIL — paciente (hold-out)",
    )
    res["confusion_path"] = str(fig)
    res["metrics_tag"] = tag
    (out / "metrics.json").write_text(json.dumps({k: v for k, v in res.items() if k != "metrics_table"}, indent=2, default=str), encoding="utf-8")
    return res


def run_folds(cfg: Cfg, tiles: pd.DataFrame, cache: Path, *, device, force: bool = False) -> dict[str, Any]:
    mil = _mil_cfg(cfg)
    folds_path = project_root() / "results" / "manifests" / "folds.csv"
    if not folds_path.is_file():
        raise FileNotFoundError(f"folds.csv ausente: {folds_path}. Rode o notebook 02.")
    folds = pd.read_csv(folds_path)
    tag = train_metrics_tag(cfg, cache.name)
    dest = project_root() / "results" / "mil" / "runs" / f"oof_{cache.name}.csv"
    summ_p = dest.parent / f"oof_{cache.name}_summary.json"
    if not force and dest.is_file() and summ_p.is_file():
        try:
            prev = json.loads(summ_p.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
        if prev.get("metrics_tag") == tag:
            print("[09] reusando OOF MIL")
            prev["reused"] = True
            return prev

    names = list(cfg.get("class_names") or [])
    seed = int(cfg.get("seed") or 42)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)
    oof_rows = []
    fold_metrics = []
    n_folds = int(mil.get("n_folds") or folds["fold"].nunique())
    for fi in range(n_folds):
        sub = apply_fold(tiles, folds, fi)
        out = project_root() / "results" / "checkpoints" / "mil" / "folds" / f"fold{fi}"
        res = train_mil_once(cfg, sub, cache, out, device=device, run_name=f"fold{fi}")
        pred = pd.read_csv(res["pred_csv"])
        pred["fold"] = fi
        oof_rows.append(pred)
        fold_metrics.append({"fold": fi, "test_f1_patient": res["test_f1_patient"], "best_epoch": res["best_epoch"]})
    oof = pd.concat(oof_rows, ignore_index=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(dest, index=False, encoding="utf-8-sig")
    agg = oof.rename(columns={"y_pred": "y_pred_soft"})
    met = patient_metrics(agg, names, pred_col="y_pred_soft", seed=seed, n_boot=n_boot)
    summary = {
        "ok": True,
        "universe": cache.name,
        "oof_f1_macro": met["f1_macro"],
        "oof_acc": met["acc"],
        "metrics_table": met,
        "folds": fold_metrics,
        "oof_csv": str(dest),
        "metrics_tag": tag,
        "n_folds": n_folds,
    }
    summ_p.write_text(json.dumps({k: v for k, v in summary.items() if k != "metrics_table"}, indent=2, default=str), encoding="utf-8")
    return summary


def run_imbalance_ablation(
    cfg: Cfg, tiles: pd.DataFrame, cache: Path, *, device, force: bool = False
) -> pd.DataFrame:
    """Item 16: treina as 4 combinações de correção de desbalanceamento.

    Roda no protocolo declarado em `mil.ablation_protocol` (default `oof`, que
    é o oficial). Com o cache CLS pronto, cada treino é só a atenção — as 4
    variantes × 5 folds custam minutos, não horas.
    """
    mil = _mil_cfg(cfg)
    if not bool(mil.get("imbalance_ablation", True)):
        return pd.DataFrame()
    names = list(cfg.get("class_names") or [])
    seed = int(cfg.get("seed") or 42)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)
    proto = str(mil.get("ablation_protocol") or "oof").strip().lower()
    tag = train_metrics_tag(cfg, cache.name)
    dest = project_root() / "results" / "mil" / "runs" / f"ablacao_desbalanceamento_{cache.name}.csv"
    meta = dest.with_suffix(".json")
    if not force and dest.is_file() and meta.is_file():
        try:
            prev = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
        if prev.get("metrics_tag") == tag and prev.get("protocol") == proto:
            print(f"[09] reusando ablação de desbalanceamento ({cache.name})")
            return pd.read_csv(dest)

    base_dir = project_root() / "results" / "checkpoints" / "mil" / "ablacao" / cache.name
    rows: list[dict[str, Any]] = []
    for var in IMBALANCE_VARIANTS:
        kw = {
            "use_class_weights": bool(var["use_class_weights"]),
            "oversample": bool(var["oversample_patients"]),
        }
        if proto == "oof":
            folds = load_folds(cfg)
            n_folds = min(int(mil.get("n_folds") or 5), n_folds_available(folds))
            frames = []
            for fi in range(n_folds):
                sub = apply_fold(tiles, folds, fi)
                res = train_mil_once(
                    cfg,
                    sub,
                    cache,
                    base_dir / str(var["tag"]) / f"fold{fi}",
                    device=device,
                    run_name=f"abl {var['tag']} f{fi}",
                    **kw,
                )
                pred = pd.read_csv(res["pred_csv"])
                pred["fold"] = fi
                frames.append(pred)
            agg = pd.concat(frames, ignore_index=True).rename(columns={"y_pred": "y_pred_soft"})
            met = patient_metrics(agg, names, pred_col="y_pred_soft", seed=seed, n_boot=n_boot)
        else:
            res = train_mil_once(
                cfg,
                tiles,
                cache,
                base_dir / str(var["tag"]) / "holdout",
                device=device,
                run_name=f"abl {var['tag']}",
                **kw,
            )
            met = res["metrics_table"]
        rows.append(
            {
                "universe": cache.name,
                "variant": str(var["tag"]),
                "protocol": proto,
                "pesos_de_classe": bool(var["use_class_weights"]),
                "oversample": bool(var["oversample_patients"]),
                **met,
            }
        )
    table = pd.DataFrame(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False, encoding="utf-8-sig")
    meta.write_text(
        json.dumps({"metrics_tag": tag, "protocol": proto}, indent=2), encoding="utf-8"
    )
    return table


def _cnn_ref_rows() -> list[dict[str, Any]]:
    p = project_root() / "results" / "relatorios" / "TABELA_OFICIAL_PACIENTE.csv"
    if not p.is_file():
        return []
    df = pd.read_csv(p)
    rows = []
    for rec in df.to_dict(orient="records"):
        model = str(rec.get("model") or "")
        if model.lower().startswith("sempre"):
            continue
        rec["source"] = "cnn_ref"
        rows.append(rec)
    return rows


def _print_mil_report(table: pd.DataFrame, dest: Path) -> None:
    print("=" * 64)
    print("09 - MIL (APENDICE, nao substitui as CNNs)")
    print("=" * 64)
    print(table.to_string(index=False))
    print(f"\nTabela: {dest}")
    print("=" * 64)


# -----------------------------------------------------------------------------
# Item 6A — o experimento A vs B, no MIL
# -----------------------------------------------------------------------------
# A = universo F5 (pós-filtro tumoral). B = universo QC (sem filtro).
# A hipótese registrada é que Normal-like e parte da Her2 vivem em epitélio e
# estroma que o BCSS rotula como "não tumor" — e o limiar de Youden 0,47 foi
# calibrado para tumor vs não-tumor, não para PAM50. Se B superar A, o filtro
# está descartando sinal de subtipo.
#
# Roda só no MIL porque o encoder Phikon é aplicado uma vez por universo e o
# cache é reaproveitado; nas CNNs isto dobraria as etapas 04 e 05. Até este
# experimento correr, o F5 continua sendo a linha oficial das CNNs — é o aviso
# que os próprios documentos do projeto deixaram.
# -----------------------------------------------------------------------------


def configured_universes(cfg: Cfg) -> list[str]:
    mil = _mil_cfg(cfg)
    raw = mil.get("universes")
    if not raw:
        raw = [mil.get("universe") or "f5"]
    seen: list[str] = []
    for u in raw:
        k = _universe_key(u)
        if k not in seen:
            seen.append(k)
    return seen


def run_mil_universe(
    cfg: Cfg,
    universe: str,
    *,
    device,
    force: bool = False,
    force_embed: bool = False,
    tiny: bool = False,
) -> dict[str, Any]:
    """Cache CLS + ABMIL hold-out + OOF + ablação, num único universo."""
    mil = _mil_cfg(cfg)
    key = _universe_key(universe)
    tiles = load_tiles(cfg, key)
    cache = cache_dir_for(key, cfg)
    n_folds = int(mil.get("n_folds") or 5)
    holdout_first = bool(mil.get("holdout_first", True))
    ablate = bool(mil.get("imbalance_ablation", True))

    n_steps = 2 + (1 if n_folds >= 2 else 0) + (1 if ablate else 0)
    etapa = progress(total=n_steps, desc=f"09 — MIL universo {key}")
    hold: dict[str, Any] = {}
    oof: dict[str, Any] = {}
    ablation = pd.DataFrame()
    try:
        embed = encode_universe(tiles, cache, cfg, device=device, tiny=tiny, force=force_embed)
        etapa.update(1)

        def _do_hold():
            nonlocal hold
            hold = run_holdout(cfg, tiles, cache, device=device, force=force)

        def _do_folds():
            nonlocal oof
            if n_folds >= 2:
                oof = run_folds(cfg, tiles, cache, device=device, force=force)

        for fn in (_do_hold, _do_folds) if holdout_first else (_do_folds, _do_hold):
            fn()
            if fn is _do_folds and n_folds < 2:
                continue
            etapa.update(1)

        if ablate:
            ablation = run_imbalance_ablation(cfg, tiles, cache, device=device, force=force)
            etapa.update(1)
    finally:
        etapa.close()
    return {
        "universe": key,
        "tiles": tiles,
        "cache": cache,
        "embed": embed,
        "holdout": hold,
        "oof": oof,
        "ablation": ablation,
    }


def run_mil(cfg: Cfg, *, force: bool = False, force_embed: bool = False, tiny: bool = False) -> Cfg:
    """Cache CLS + ABMIL hold-out + 5-fold OOF, para cada universo. Apêndice.

    Com `mil.universes: [f5, qc]` roda o experimento A vs B do item 6.
    Saída: results/relatorios/MIL_PACIENTE.csv e MIL_UNIVERSO_A_vs_B.csv
    """
    apply_seed(cfg)
    apply_torch_runtime(cfg)
    mil = _mil_cfg(cfg)
    if not bool(mil.get("appendix", True)):
        raise ValueError("Contrato: mil.appendix deve ser true — MIL não substitui as CNNs.")
    names = list(cfg.get("class_names") or [])
    seed = int(cfg.get("seed") or 42)
    n_boot = int((cfg.get("eval") or {}).get("bootstrap_n") or 1000)
    device = get_device()
    universes = configured_universes(cfg)

    runs = [
        run_mil_universe(cfg, u, device=device, force=force, force_embed=force_embed, tiny=tiny)
        for u in universes
    ]

    rows: list[dict[str, Any]] = []
    ab_rows: list[dict[str, Any]] = []
    ablations = []
    luma_done = False
    for run in runs:
        key = run["universe"]
        lbl = "A_f5" if key == "f5" else "B_qc"
        hold, oof = run["holdout"], run["oof"]
        pred = pd.read_csv(hold["pred_csv"])
        if not luma_done:
            luma = always_luma(pred["patient_id"], pred["y_true"], names)
            luma_met = patient_metrics(luma, names, seed=seed, n_boot=n_boot)
            rows.append(
                {"model": "sempre_LumA", "universe": lbl, "protocol": "hold-out", "source": "baseline", **luma_met}
            )
            luma_done = True
        hmet = hold.get("metrics_table") or patient_metrics(
            pred.rename(columns={"y_pred": "y_pred_soft"}), names, seed=seed, n_boot=n_boot
        )
        rows.append(
            {"model": "mil_abmil", "universe": lbl, "protocol": "hold-out", "source": "appendix", **hmet}
        )
        omet = None
        if oof:
            omet = oof.get("metrics_table")
            if omet is None and oof.get("oof_csv") and Path(oof["oof_csv"]).is_file():
                odf = pd.read_csv(oof["oof_csv"]).rename(columns={"y_pred": "y_pred_soft"})
                omet = patient_metrics(odf, names, seed=seed, n_boot=n_boot)
            if omet:
                rows.append(
                    {"model": "mil_abmil", "universe": lbl, "protocol": "oof", "source": "appendix", **omet}
                )
        # A comparação A vs B usa o OOF, que é o número oficial.
        ab_rows.append(
            {
                "universo": lbl,
                "descricao": "pos-filtro tumoral (F5)" if key == "f5" else "sem filtro tumoral (QC)",
                "n_tiles": int(len(run["tiles"])),
                "n_patients": int(run["tiles"]["patient_id"].nunique()),
                **{k: v for k, v in (omet or hmet).items()},
                "protocol": "oof" if omet else "hold-out",
            }
        )
        if len(run["ablation"]):
            ablations.append(run["ablation"])
    rows.extend(_cnn_ref_rows())
    table = pd.DataFrame(rows)
    rel = project_root() / "results" / "relatorios"
    rel.mkdir(parents=True, exist_ok=True)
    dest = rel / "MIL_PACIENTE.csv"
    table.to_csv(dest, index=False, encoding="utf-8-sig")

    ab_table = pd.DataFrame(ab_rows)
    ab_dest = rel / "MIL_UNIVERSO_A_vs_B.csv"
    ab_table.to_csv(ab_dest, index=False, encoding="utf-8-sig")
    abl_dest = None
    if ablations:
        abl = pd.concat(ablations, ignore_index=True)
        abl_dest = rel / "MIL_ABLACAO_DESBALANCEAMENTO.csv"
        abl.to_csv(abl_dest, index=False, encoding="utf-8-sig")
    _print_mil_report(table, dest)
    print("\nItem 6A — A vs B (universo do MIL)")
    print("-" * 64)
    print(
        ab_table.loc[
            :, [c for c in ("universo", "descricao", "n_tiles", "n_patients", "protocol", "n", "acc", "f1_macro", "f1_ci_lo", "f1_ci_hi") if c in ab_table.columns]
        ].to_string(index=False)
    )
    if len(universes) < 2:
        print("  (só um universo configurado; ponha mil.universes: [f5, qc] para rodar A vs B)")
    if ablations:
        print("\nItem 16 — ablação da correção de desbalanceamento")
        print("-" * 64)
        print(
            abl.loc[
                :, [c for c in ("universe", "variant", "protocol", "n", "acc", "f1_macro", "f1_ci_lo", "f1_ci_hi") if c in abl.columns]
            ].to_string(index=False)
        )
    print("=" * 64)

    first = runs[0]
    out = {
        "ok": True,
        "status": "appendix",
        "stage": "09",
        "universes": universes,
        "universe": first["universe"],
        "n_tiles": int(len(first["tiles"])),
        "n_patients": int(first["tiles"]["patient_id"].nunique()),
        "cache_dir": str(first["cache"]),
        "embed": {k: v for k, v in first["embed"].items() if k != "metrics_tag"},
        "holdout": {k: v for k, v in first["holdout"].items() if k != "metrics_table"},
        "oof": {k: v for k, v in first["oof"].items() if k != "metrics_table"} if first["oof"] else None,
        "table_path": str(dest),
        "universe_table_path": str(ab_dest),
        "ablation_table_path": str(abl_dest) if abl_dest else None,
        "universe_preview": ab_table.to_dict(orient="records"),
        "ablation_preview": abl.to_dict(orient="records") if ablations else [],
        "confusion_path": first["holdout"].get("confusion_path"),
        "best_path": first["holdout"].get("best_path"),
        "table_preview": table.to_dict(orient="records"),
    }
    (rel / "mil_summary.json").write_text(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("table_preview", "ablation_preview")},
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    return out
