"""Diretório de uma execução. Artefacto final não é sobrescrito."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from lib.artigo.protocol import ProtocolError, json_safe, scientific_hash

Cfg = dict[str, Any]


def artigo_root(cfg: Cfg) -> Path:
    root = Path(cfg["_project_root"])
    rel = Path(str((cfg.get("paths") or {}).get("artigo_root") or "results/artigo"))
    return rel if rel.is_absolute() else root / rel


def new_run_dir(cfg: Cfg) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = artigo_root(cfg) / "runs"
    dest = base / stamp
    suffix = 2
    while dest.exists():
        dest = base / f"{stamp}_{suffix}"
        suffix += 1
    dest.mkdir(parents=True)
    return dest


def write_once(path: Path, text: str) -> None:
    path = Path(path)
    if path.exists():
        raise ProtocolError(f"recusa sobrescrever {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_once(path: Path, payload: Any) -> None:
    write_once(path, json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n")


def commit_new(tmp: Path, dest: Path) -> None:
    dest = Path(dest)
    if dest.exists():
        raise ProtocolError(f"recusa sobrescrever {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


def write_bytes_once(path: Path, data: bytes) -> None:
    path = Path(path)
    if path.exists():
        raise ProtocolError(f"recusa sobrescrever {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def open_run(cfg: Cfg, *, resume: Path | None = None) -> Path:
    if resume is not None:
        run = Path(resume)
        stamp = run / "protocol_hash.txt"
        if not stamp.is_file():
            raise ProtocolError(f"execução sem hash de protocolo: {run}")
        current = scientific_hash(cfg)
        saved = stamp.read_text(encoding="utf-8").strip()
        if saved != current:
            raise ProtocolError(
                "o YAML científico mudou desde esta execução; comece um diretório novo"
            )
        return run
    run = new_run_dir(cfg)
    raw_yaml = Path(cfg["_yaml_path"]).read_text(encoding="utf-8")
    write_once(run / "config.yaml", raw_yaml)
    write_once(run / "protocol_hash.txt", scientific_hash(cfg) + "\n")
    return run
