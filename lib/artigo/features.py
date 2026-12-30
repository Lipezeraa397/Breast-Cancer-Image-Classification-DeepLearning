"""Extracção congelada, uma passagem, sem augmentação. O disco guarda float16 cru."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lib.artigo.protocol import ProtocolError

Cfg = dict[str, Any]


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ProtocolError(f"embedding inválido: {getattr(x, 'shape', None)}")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-8)


def prepare_bag(embeddings: np.ndarray, *, l2: bool) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    if l2:
        x = l2_normalize(x)
    return np.ascontiguousarray(x)


class FeatureStore:
    """Lê `.npy` cru ou um dicionário em memória. Não normaliza."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        arrays: dict[str, np.ndarray] | None = None,
        index: dict[str, list[str]] | None = None,
        expected_dim: int | None = None,
    ):
        self.root = Path(root) if root is not None else None
        self.arrays = arrays
        self.index = index or {}
        self.expected_dim = expected_dim
        self._dim: int | None = expected_dim

    def path_of(self, patient_id: str) -> Path:
        if self.root is None:
            raise ProtocolError("cache em disco não foi configurada")
        return self.root / f"{patient_id}.npy"

    def load(self, patient_id: str) -> np.ndarray:
        pid = str(patient_id)
        if self.arrays is not None:
            if pid not in self.arrays:
                raise ProtocolError(f"sem embedding para {pid}")
            x = np.asarray(self.arrays[pid], dtype=np.float32)
        else:
            path = self.path_of(pid)
            if not path.is_file():
                raise ProtocolError(f"embedding em falta: {path}")
            x = np.load(path).astype(np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ProtocolError(f"{pid} ficou sem tile no embedding")
        dim = int(x.shape[1])
        if self._dim is None:
            self._dim = dim
        elif dim != self._dim:
            raise ProtocolError(f"{pid} tem dimensão {dim}; o extrator tem {self._dim}")
        return x

    def tile_ids(self, patient_id: str) -> list[str]:
        pid = str(patient_id)
        if pid in self.index:
            return list(self.index[pid])
        if self.root is not None:
            sidecar = self.root / f"{pid}.index.json"
            if sidecar.is_file():
                return list(json.loads(sidecar.read_text(encoding="utf-8")))
        return [f"{pid}:{i}" for i in range(self.load(pid).shape[0])]

    def assert_patients(self, patient_ids: list[str]) -> None:
        for pid in patient_ids:
            x = self.load(pid)
            ids = self.tile_ids(pid)
            if len(ids) != int(x.shape[0]):
                raise ProtocolError(f"{pid}: índice de tiles ({len(ids)}) ≠ linhas ({x.shape[0]})")


def imagenet_transform(cfg: Cfg):
    from torchvision import transforms

    spec = cfg["features"]["transform"]
    return transforms.Compose(
        [
            transforms.Resize(int(spec["resize"])),
            transforms.CenterCrop(int(spec["center_crop"])),
            transforms.ToTensor(),
            transforms.Normalize(tuple(spec["mean"]), tuple(spec["std"])),
        ]
    )


def assert_norm_matches(got_mean, got_std, cfg: Cfg, *, where: str) -> None:
    want_mean = np.asarray(cfg["features"]["transform"]["mean"], dtype=np.float64)
    want_std = np.asarray(cfg["features"]["transform"]["std"], dtype=np.float64)
    if not np.allclose(got_mean, want_mean, atol=1e-6) or not np.allclose(got_std, want_std, atol=1e-6):
        raise ProtocolError(
            f"normalização de {where} {got_mean} / {got_std} não é a travada no YAML"
        )


def _sha256_state_dict(model) -> str:
    import hashlib

    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(str(key).encode("utf-8"))
        array = value.detach().cpu().contiguous().numpy()
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def load_encoder(name: str, cfg: Cfg):
    """Devolve o encoder congelado, a dimensão e um registo da versão dos pesos."""
    import torch

    from lib.common import apply_project_caches

    apply_project_caches(cfg)
    name = str(name)
    if name == "phikon_v2" and not bool(cfg["extractors"]["phikon_v2"]["enabled"]):
        raise ProtocolError("Phikon-v2 está fora da execução primária")
    if name == "phikon":
        from transformers import AutoImageProcessor, ViTModel

        repo = cfg["extractors"]["phikon"]["repo"]
        processor = AutoImageProcessor.from_pretrained(repo)
        assert_norm_matches(processor.image_mean, processor.image_std, cfg, where=repo)
        model = ViTModel.from_pretrained(repo, add_pooling_layer=False)
        dim = int(model.config.hidden_size)
    elif name == "uni":
        import timm
        from huggingface_hub import hf_hub_download

        spec = cfg["extractors"]["uni"]
        repo = spec["repo"]
        try:
            model = timm.create_model(
                "hf-hub:MahmoodLab/uni",
                pretrained=True,
                init_values=1e-5,
                dynamic_img_size=True,
                num_classes=0,
            )
        except Exception:
            local = hf_hub_download(repo_id=repo, filename=str(spec["weights_file"]))
            model = timm.create_model(
                spec["timm_arch"],
                img_size=224,
                patch_size=16,
                init_values=1e-5,
                num_classes=0,
                dynamic_img_size=True,
            )
            model.load_state_dict(torch.load(local, map_location="cpu", weights_only=False), strict=True)
        mean = model.pretrained_cfg.get("mean", cfg["features"]["transform"]["mean"])
        std = model.pretrained_cfg.get("std", cfg["features"]["transform"]["std"])
        assert_norm_matches(mean, std, cfg, where=repo)
        dim = int(getattr(model, "num_features", spec["dim"]))
    elif name == "phikon_v2":
        from transformers import AutoImageProcessor, ViTModel

        repo = cfg["extractors"]["phikon_v2"]["repo"]
        processor = AutoImageProcessor.from_pretrained(repo)
        assert_norm_matches(processor.image_mean, processor.image_std, cfg, where=repo)
        model = ViTModel.from_pretrained(repo, add_pooling_layer=False)
        dim = int(model.config.hidden_size)
    else:
        raise ProtocolError(f"extrator desconhecido: {name}")
    expected = int(cfg["extractors"][name]["dim"])
    if dim != expected:
        raise ProtocolError(f"{name} devolveu dimensão {dim}; o protocolo trava {expected}")
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    identity = {
        "extractor": name,
        "dim": dim,
        "weights_sha256": _sha256_state_dict(model),
        "augment": False,
        "dtype": "float16",
        "token": "cls",
    }
    return model, identity


def embed_cls(model, name: str, pixels):
    import torch

    with torch.no_grad():
        if name in {"phikon", "phikon_v2"}:
            hidden = model(pixel_values=pixels).last_hidden_state[:, 0, :]
        else:
            hidden = model.forward_features(pixels)
            if hidden.ndim == 3:
                hidden = hidden[:, 0, :]
        return hidden


def save_patient_embedding(root: Path, patient_id: str, embeddings: np.ndarray, tile_ids: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    array_path = root / f"{patient_id}.npy"
    index_path = root / f"{patient_id}.index.json"
    if array_path.exists() or index_path.exists():
        raise ProtocolError(f"embedding já existe para {patient_id}")
    if len(tile_ids) != int(embeddings.shape[0]):
        raise ProtocolError(f"{patient_id}: índice e matriz discordam")
    tmp = array_path.with_suffix(".tmp.npy")
    with tmp.open("wb") as handle:
        np.save(handle, np.asarray(embeddings, dtype=np.float16))
    tmp.replace(array_path)
    index_path.write_text(json.dumps(list(tile_ids), ensure_ascii=False), encoding="utf-8")


def extract_cohort(cfg: Cfg, frame, *, extractor: str, cache_dir: Path, batch_size: int) -> dict[str, Any]:
    """Uma passagem por paciente. Retoma o paciente cujo `.npy` já tem o tamanho certo."""
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif bool(cfg.get("runtime", {}).get("allow_cpu")):
        device = torch.device("cpu")
    else:
        raise ProtocolError("a extracção exige GPU; runtime.allow_cpu está desligado")
    model, identity = load_encoder(extractor, cfg)
    model.to(device)
    transform = imagenet_transform(cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "_meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous.get("weights_sha256") != identity["weights_sha256"]:
            raise ProtocolError("a cache de embeddings foi feita com outros pesos")
    else:
        meta_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")

    class _Tiles(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            row = self.rows[idx]
            image = Image.open(row["abs_path"]).convert("RGB")
            return transform(image), row["tile_path"]

    import time

    from lib.artigo.protocol import safe_log

    done = 0
    timed = False
    for patient_id, group in frame.groupby(frame["patient_id"].astype(str), sort=True):
        dest = cache_dir / f"{patient_id}.npy"
        if dest.is_file():
            existing = np.load(dest, mmap_mode="r")
            if existing.shape == (len(group), identity["dim"]):
                done += 1
                continue
            raise ProtocolError(f"embedding incompleto ou com forma errada: {dest}")
        rows = []
        for _, row in group.sort_values("tile_path").iterrows():
            rows.append(
                {
                    "abs_path": str(Path(cfg["paths"]["data_root"]) / row["tile_path"]),
                    "tile_path": str(row["tile_path"]),
                }
            )
        loader = DataLoader(
            _Tiles(rows),
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=int(cfg.get("runtime", {}).get("num_workers") or 0),
        )
        parts = []
        ids: list[str] = []
        started = time.perf_counter()
        for pixels, paths in loader:
            parts.append(embed_cls(model, extractor, pixels.to(device)).cpu().numpy())
            ids.extend([str(item) for item in paths])
        save_patient_embedding(cache_dir, str(patient_id), np.concatenate(parts, axis=0), ids)
        if not timed:
            elapsed = max(time.perf_counter() - started, 1e-6)
            identity["first_patient_tiles"] = int(len(ids))
            identity["first_patient_seconds"] = float(elapsed)
            identity["first_patient_tiles_per_second"] = float(len(ids) / elapsed)
            safe_log(
                f"extracao {extractor} primeiro paciente {len(ids)} tiles em {elapsed:.1f}s "
                f"({identity['first_patient_tiles_per_second']:.1f} tiles/s)"
            )
            timed = True
        done += 1
    store = FeatureStore(root=cache_dir, expected_dim=identity["dim"])
    store.assert_patients(sorted(frame["patient_id"].astype(str).unique()))
    timing_path = cache_dir / "_timing.json"
    if timed and not timing_path.exists():
        timing_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"extractor": extractor, "patients": done, "cache": str(cache_dir), **identity}
