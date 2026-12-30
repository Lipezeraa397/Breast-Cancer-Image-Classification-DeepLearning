"""TileDataset, augs 4.4 e DataLoader alinhado ao perfil de hardware."""

from __future__ import annotations

from lib.common import project_root, resolve

import random
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

Cfg = dict[str, Any]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRot90:
    """Rotação em k×90° (sem interpolação de ângulo contínuo)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        k = random.randint(0, 3)
        if k == 0:
            return img
        return img.rotate(90 * k, expand=False)


def seed_worker(worker_id: int) -> None:
    """Semente por worker. Função de módulo para o spawn do Windows."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class StochasticBackground:
    """Com probabilidade p, troca o fundo por gaussian ou blur. Só no treino.

    A classe fica no topo do módulo para o DataLoader conseguir serializá-la
    no Windows. Val e teste oficiais não recebem esta transformação.
    """

    def __init__(self, p: float, modes: list[str], mean: float, std: float, radius: float):
        from lib.backgrounds import BackgroundTransform

        self.p = float(p)
        self.modes = [str(m).strip().lower() for m in modes if str(m).strip().lower() in ("gaussian", "blur")]
        self.transforms = [
            BackgroundTransform(mode, float(mean), float(std), float(radius)) for mode in self.modes
        ]

    def __call__(self, img: Image.Image, src_path: str = "") -> Image.Image:
        if not self.transforms or random.random() >= self.p:
            return img
        chosen = self.transforms[random.randrange(len(self.transforms))]
        return chosen(img, src_path=src_path)


def training_background(cfg: Cfg, *, is_training: bool) -> Optional[StochasticBackground]:
    if not is_training:
        return None
    aug = cfg.get("augment") or {}
    p = float(aug.get("background_p") or 0.0)
    if p <= 0.0:
        return None
    modes = list(aug.get("background_modes") or ["gaussian", "blur"])
    bg = cfg.get("background") or {}
    return StochasticBackground(
        p,
        modes,
        float(bg.get("noise_mean") or 128.0),
        float(bg.get("noise_std") or 40.0),
        float(bg.get("blur_radius") or 12.0),
    )


def tile_balance_weights(df: pd.DataFrame) -> torch.Tensor:
    """Peso do tile = 1 / (N_pacientes_da_classe * N_tiles_do_paciente).

    Dentro de uma classe, cada paciente soma o mesmo peso, independentemente
    do tamanho da lâmina. Entre classes, o total também fica empatado.
    """
    work = df.reset_index(drop=True)
    if work.empty:
        return torch.zeros(0, dtype=torch.double)
    labels = work["label_idx"].astype(int)
    n_patients = work.groupby("label_idx")["patient_id"].nunique()
    n_tiles = work.groupby("patient_id")["patient_id"].transform("size").astype(float)
    n_pat = labels.map(n_patients).astype(float).clip(lower=1.0)
    weights = 1.0 / (n_pat.to_numpy(dtype=float) * np.maximum(n_tiles.to_numpy(dtype=float), 1.0))
    return torch.tensor(weights, dtype=torch.double)


def make_balanced_sampler(df: pd.DataFrame, seed: int = 42) -> WeightedRandomSampler:
    weights = tile_balance_weights(df)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=weights,
        num_samples=int(len(df)),
        replacement=True,
        generator=generator,
    )


def _jitter_from_cfg(aug: dict[str, Any]):
    from torchvision import transforms

    p = aug.get("color_jitter_params") or {}
    return transforms.ColorJitter(
        brightness=float(p.get("brightness", 0.15)),
        contrast=float(p.get("contrast", 0.15)),
        saturation=float(p.get("saturation", 0.10)),
        hue=float(p.get("hue", 0.02)),
    )


def build_transforms(cfg: Cfg, *, is_training: bool):
    from torchvision import transforms

    size = int((cfg.get("data") or {}).get("image_size") or 224)
    aug = cfg.get("augment") or {}
    ops: list[Any] = [transforms.Resize((size, size))]
    if is_training:
        if bool(aug.get("hflip", True)):
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if bool(aug.get("vflip", True)):
            ops.append(transforms.RandomVerticalFlip(p=0.5))
        if bool(aug.get("rot90", True)):
            ops.append(RandomRot90())
        if bool(aug.get("color_jitter", True)):
            ops.append(_jitter_from_cfg(aug))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class TileDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[Callable] = None,
        *,
        path_col: str = "path",
        label_col: str = "label_idx",
        bg_fn: Optional[Callable] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.path_col = path_col
        self.label_col = label_col
        self.bg_fn = bg_fn
        self.paths = self.df[path_col].astype(str).tolist()
        self.labels = self.df[label_col].astype(int).tolist()
        self.patients = (
            self.df["patient_id"].astype(str).tolist()
            if "patient_id" in self.df.columns
            else [""] * len(self.df)
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.bg_fn is not None:
            img = self.bg_fn(img, src_path=path)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx]), path, self.patients[idx]


def make_loader(
    df: pd.DataFrame,
    cfg: Cfg,
    *,
    is_training: bool,
    batch_size: int,
    bg_fn: Optional[Callable] = None,
    shuffle: Optional[bool] = None,
    sampler: Optional[WeightedRandomSampler] = None,
) -> DataLoader:
    tf = build_transforms(cfg, is_training=is_training)
    if bg_fn is None:
        bg_fn = training_background(cfg, is_training=is_training)
    ds = TileDataset(df, tf, bg_fn=bg_fn)
    data = cfg.get("data") or {}
    hw = cfg.get("hardware") or {}
    nw = int(data.get("num_workers") if data.get("num_workers") is not None else hw.get("num_workers") or 0)
    pin = bool(data.get("pin_memory", hw.get("pin_memory", False)))
    if sampler is not None:
        shuffle = False
    elif shuffle is None:
        shuffle = bool(is_training)
    kw: dict[str, Any] = {
        "batch_size": int(batch_size),
        "num_workers": max(0, nw),
        "pin_memory": pin,
        "drop_last": False,
    }
    if sampler is not None:
        kw["sampler"] = sampler
    else:
        kw["shuffle"] = bool(shuffle)
    if nw > 0:
        kw["persistent_workers"] = bool(data.get("persistent_workers", hw.get("persistent_workers", False)))
        kw["worker_init_fn"] = seed_worker
        pf = data.get("prefetch_factor", hw.get("prefetch_factor"))
        if pf is not None:
            kw["prefetch_factor"] = int(pf)
    return DataLoader(ds, **kw)


def subset_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    s = str(split).strip().lower()
    return df.loc[df["split"].astype(str).str.lower() == s].copy()


def cap_df(df: pd.DataFrame, n: Optional[int], seed: int = 42) -> pd.DataFrame:
    if n is None or int(n) <= 0 or len(df) <= int(n):
        return df
    return df.sample(n=int(n), random_state=int(seed)).reset_index(drop=True)


def load_qc_manifest(cfg: Cfg) -> pd.DataFrame:
    p = resolve(cfg, "qc_manifest")
    if not p.is_file():
        raise FileNotFoundError(f"Manifesto QC ausente: {p}. Rode o notebook 01.")
    return pd.read_csv(p)


def load_holdout(cfg: Cfg) -> pd.DataFrame:
    p = project_root() / "results" / "manifests" / "split_holdout.csv"
    if not p.is_file():
        raise FileNotFoundError(f"Hold-out ausente: {p}. Rode o notebook 02.")
    return pd.read_csv(p)


def tumor_manifest_path(cfg: Cfg | None = None) -> Path:
    if cfg is not None:
        paths = cfg.get("paths") or {}
        raw = paths.get("tumor_manifest")
        if raw:
            return resolve(cfg, "tumor_manifest")
    return project_root() / "results" / "manifests" / "tiles_manifest_tumor.csv"


def load_tumor_manifest(cfg: Cfg) -> pd.DataFrame:
    p = tumor_manifest_path(cfg)
    if not p.is_file():
        raise FileNotFoundError(f"Manifesto tumoral ausente: {p}. Rode o notebook 03.")
    return pd.read_csv(p)


def load_universe(cfg: Cfg) -> pd.DataFrame:
    """Tiles oficiais de treino: tumor_f5 com coluna split."""
    df = load_tumor_manifest(cfg)
    if "split" not in df.columns:
        hold = load_holdout(cfg)
        from lib.split import apply_holdout

        df = apply_holdout(df, hold)
    return df
