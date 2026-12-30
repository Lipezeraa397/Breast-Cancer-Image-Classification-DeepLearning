"""Manifesto do universo principal: tecido ≥ 80%, sem filtro tumoral, sem split manual."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd

from lib.artigo.protocol import (
    CLASS_NAMES,
    ProtocolError,
    assert_label_matches_index,
)

Cfg = dict[str, Any]

MANIFEST_COLUMNS = [
    "patient_id",
    "slide_id",
    "site",
    "tile_path",
    "tissue_fraction",
    "pam50",
    "label_idx",
    "file_sha256",
    "file_size",
]


def data_root(cfg: Cfg) -> Path:
    return Path(str(cfg["paths"]["data_root"]))


def qc_csv_path(cfg: Cfg) -> Path:
    root = Path(cfg["_project_root"])
    rel = Path(str(cfg["paths"]["qc_csv"]))
    return rel if rel.is_absolute() else root / rel


def relative_tile_path(absolute: str, root: Path) -> str:
    raw = str(absolute).replace("\\", "/")
    root_raw = str(root).replace("\\", "/").rstrip("/")
    if not raw.casefold().startswith(root_raw.casefold() + "/"):
        raise ProtocolError(f"tile fora da raiz dos dados: {absolute}")
    return raw[len(root_raw) + 1 :]


def read_qc_frame(cfg: Cfg) -> pd.DataFrame:
    path = qc_csv_path(cfg)
    if not path.is_file():
        raise ProtocolError(f"manifesto de QC ausente: {path}")
    frame = pd.read_csv(path)
    rename = {"label": "pam50", "tissue_ratio": "tissue_fraction", "path": "absolute_path"}
    frame = frame.rename(columns=rename)
    need = {"absolute_path", "patient_id", "slide_id", "site", "pam50", "label_idx", "tissue_fraction"}
    missing = need - set(frame.columns)
    if missing:
        raise ProtocolError(f"QC sem colunas {sorted(missing)}")
    root = data_root(cfg)
    frame = frame.copy()
    frame["tile_path"] = [relative_tile_path(p, root) for p in frame["absolute_path"].astype(str)]
    frame["patient_id"] = frame["patient_id"].astype(str)
    frame["slide_id"] = frame["slide_id"].astype(str)
    frame["site"] = frame["site"].astype(str)
    frame["pam50"] = frame["pam50"].astype(str)
    frame["label_idx"] = frame["label_idx"].astype(int)
    frame["tissue_fraction"] = frame["tissue_fraction"].astype(float)
    return frame


def assert_universe(frame: pd.DataFrame, cfg: Cfg) -> dict[str, Any]:
    uni = cfg["universe"]
    minimum = float(uni["min_tissue_fraction"])
    if bool(uni["tumor_filter"]):
        raise ProtocolError("o universo principal não leva filtro tumoral")
    if "split" in frame.columns and frame["split"].notna().any():
        raise ProtocolError("o split não pode vir preenchido no manifesto de QC")
    below = int((frame["tissue_fraction"] < minimum).sum())
    if below:
        raise ProtocolError(f"{below} tiles abaixo do tecido mínimo {minimum}")
    if int(frame["tile_path"].duplicated().sum()):
        raise ProtocolError("tile_path repetido")
    for _, row in frame[["pam50", "label_idx"]].drop_duplicates().iterrows():
        assert_label_matches_index(str(row["pam50"]), int(row["label_idx"]))
    patients = frame.groupby("patient_id")
    if int((patients["pam50"].nunique() > 1).sum()) or int((patients["site"].nunique() > 1).sum()):
        raise ProtocolError("paciente com sítio ou PAM50 inconsistente")
    empty = sorted(set(frame["patient_id"]) - set(frame.loc[frame["tile_path"].ne(""), "patient_id"]))
    if empty:
        raise ProtocolError(f"paciente sem tile: {empty[:8]}")
    n_patients = int(frame["patient_id"].nunique())
    n_tiles = int(len(frame))
    by_class = {name: int((frame.drop_duplicates("patient_id")["pam50"] == name).sum()) for name in CLASS_NAMES}
    tiles_by_class = {name: int((frame["pam50"] == name).sum()) for name in CLASS_NAMES}
    by_site = {site: int(frame.loc[frame["site"] == site, "patient_id"].nunique()) for site in ("A2", "E2")}
    expect_p = {str(k): int(v) for k, v in uni["expected_patients_by_class"].items()}
    expect_t = {str(k): int(v) for k, v in uni["expected_tiles_by_class"].items()}
    expect_s = {str(k): int(v) for k, v in uni["expected_patients_by_site"].items()}
    if n_patients != int(uni["expected_patients"]) or by_class != expect_p or by_site != expect_s:
        raise ProtocolError(
            f"contagem de pacientes inesperada: n={n_patients} classes={by_class} sítios={by_site}"
        )
    if n_tiles != int(uni["expected_tiles"]) or tiles_by_class != expect_t:
        raise ProtocolError(f"contagem de tiles inesperada: n={n_tiles} classes={tiles_by_class}")
    return {
        "n_patients": n_patients,
        "n_tiles": n_tiles,
        "patients_by_class": by_class,
        "tiles_by_class": tiles_by_class,
        "patients_by_site": by_site,
        "min_tissue_fraction": float(frame["tissue_fraction"].min()),
        "tumor_filter": False,
    }


def canonical_manifest_bytes(frame: pd.DataFrame) -> bytes:
    out = frame.loc[:, MANIFEST_COLUMNS].sort_values("tile_path").reset_index(drop=True)
    return out.to_csv(index=False, lineterminator="\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_tiles(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
    out = frame.copy()
    digests: list[str] = []
    sizes: list[int] = []
    for rel in out["tile_path"].astype(str):
        path = root / rel
        if not path.is_file():
            raise ProtocolError(f"tile em falta para o hash: {rel}")
        digests.append(sha256_file(path))
        sizes.append(int(path.stat().st_size))
    out["file_sha256"] = digests
    out["file_size"] = sizes
    return out


def build_manifest_frame(cfg: Cfg, *, hash_files: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = read_qc_frame(cfg)
    summary = assert_universe(raw, cfg)
    frame = pd.DataFrame(
        {
            "patient_id": raw["patient_id"],
            "slide_id": raw["slide_id"],
            "site": raw["site"],
            "tile_path": raw["tile_path"],
            "tissue_fraction": raw["tissue_fraction"],
            "pam50": raw["pam50"],
            "label_idx": raw["label_idx"],
            "file_sha256": "",
            "file_size": -1,
        }
    )
    if hash_files:
        frame = hash_tiles(frame, data_root(cfg))
        summary["hashes_complete"] = True
    else:
        summary["hashes_complete"] = False
    blob = canonical_manifest_bytes(frame)
    summary["manifest_sha256"] = sha256_bytes(blob)
    summary["qc_csv_sha256"] = sha256_file(qc_csv_path(cfg))
    summary["split_preenchido_em"] = "splits.json"
    summary["n_hash"] = int((frame["file_sha256"].astype(str) != "").sum())
    return frame, summary


def absolute_tile(cfg: Cfg, relative: str) -> Path:
    return data_root(cfg) / str(relative)
