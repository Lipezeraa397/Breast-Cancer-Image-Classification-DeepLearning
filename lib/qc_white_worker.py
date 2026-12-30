"""Worker de QC por pixels brancos (luma). Importável pelos processos spawn no Windows."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from typing import Tuple

import numpy as np
from PIL import Image, ImageFile

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

_CFG = None  # min_side, white_th, min_tissue, use_draft


def init_worker(min_side: int, white_th: float, min_tissue: float, use_draft: bool) -> None:
    global _CFG
    _CFG = (int(min_side), float(white_th), float(min_tissue), bool(use_draft))


def white_metrics(path: str) -> Tuple[float, float, bool, bool]:
    """Devolve (tissue_ratio, white_ratio, keep, ok).

    `ok=False` marca JPEG ilegível/vazio. Sem essa flag, a falha ficaria
    indistinguível de um tile legitimamente todo branco (tissue=0), e a
    etapa 01 reportaria cobertura completa mesmo com ficheiros corrompidos.
    """
    min_side, white_th, min_tissue, use_draft = _CFG
    try:
        with Image.open(path) as im:
            if use_draft and min_side > 0:
                im.draft("L", (min_side, min_side))
            im = im.convert("L")
            w, h = im.size
            if min(w, h) > min_side * 2:
                im = im.resize((min_side, min_side), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
        n = int(arr.size)
        if n <= 0:
            return 0.0, 1.0, False, False
        white_ratio = float(np.count_nonzero(arr >= white_th)) / float(n)
        tissue_ratio = 1.0 - white_ratio
        return tissue_ratio, white_ratio, bool(tissue_ratio >= min_tissue), True
    except Exception:
        return 0.0, 1.0, False, False
