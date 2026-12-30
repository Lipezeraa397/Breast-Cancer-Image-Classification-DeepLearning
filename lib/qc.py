"""Etapa 01 — QC de tecido por pixels brancos (ratio ≥ 80%) e manifesto A2∪E2.

Critério (igual ao notebook A2E2): pixel branco = luma ≥ limiar (230);
`tissue_ratio = 1 − white_ratio`; keep se `tissue_ratio >= min_tissue_ratio`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

from lib.common import progress, project_root, resolve

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

Cfg = dict[str, Any]

QC_METRICS_VERSION = 1  # contagem de pixels brancos em luma (não é o QC combined OD/sat)
_IMG_EXTS = {".jpg", ".jpeg"}
_PATIENT_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]+)", re.IGNORECASE)
_PAM50 = {
    "basal": "BRCA.Basal",
    "brca.basal": "BRCA.Basal",
    "her2": "BRCA.Her2",
    "brca.her2": "BRCA.Her2",
    "luma": "BRCA.LumA",
    "brca.luma": "BRCA.LumA",
    "lumb": "BRCA.LumB",
    "brca.lumb": "BRCA.LumB",
    "normal": "BRCA.Normal",
    "brca.normal": "BRCA.Normal",
    "normal-like": "BRCA.Normal",
}
MANIFEST_COLS = [
    "path",
    "patient_id",
    "slide_id",
    "filename",
    "site",
    "label",
    "label_idx",
    "tissue_ratio",
    "white_ratio",
]


@dataclass(frozen=True)
class WhiteQcParams:
    min_tissue_ratio: float = 0.80
    max_white_ratio: float = 0.20
    white_brightness_threshold: float = 230.0
    min_side: int = 128
    use_draft: bool = True
    max_workers: int = 0
    chunksize: int = 128
    omp_num_threads: int = 1
    n_samples: int = 4
    max_tasks_per_child: int = 4000

    def metrics_tag(self) -> str:
        payload = {
            "v": QC_METRICS_VERSION,
            "wt": self.white_brightness_threshold,
            "side": self.min_side,
            "draft": bool(self.use_draft),
        }
        return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def params_from_cfg(cfg: Cfg) -> WhiteQcParams:
    qc = cfg.get("qc") or {}
    return WhiteQcParams(
        min_tissue_ratio=float(qc.get("min_tissue_ratio") or 0.80),
        max_white_ratio=float(qc.get("max_white_ratio") or 0.20),
        white_brightness_threshold=float(qc.get("white_brightness_threshold") or 230.0),
        min_side=int(qc.get("min_side") or 128),
        use_draft=bool(qc.get("jpeg_draft", qc.get("use_draft", True))),
        max_workers=int(qc.get("max_workers") or 0),
        chunksize=int(qc.get("chunksize") or 128),
        omp_num_threads=int(qc.get("omp_num_threads") or 1),
        n_samples=int(qc.get("n_samples") or 4),
    )


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def patient_id_from_text(text: str) -> Optional[str]:
    m = _PATIENT_RE.search(str(text).replace("\\", "/"))
    return m.group(1).upper() if m else None


def site_from_patient(patient_id: str) -> str:
    parts = str(patient_id).split("-")
    return parts[1].upper() if len(parts) >= 2 else ""


def normalize_pam50(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "na", ""}:
        return None
    key = s.lower().replace(" ", "")
    return _PAM50.get(key, s if s.startswith("BRCA.") else None)


def _read_table(path: Path, *, sep_hint: Optional[str] = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Tabela ausente: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    seps = [sep_hint, ";", ",", "\t"] if sep_hint else [";", ",", "\t"]
    seen: set[str] = set()
    for sep in seps:
        if not sep or sep in seen:
            continue
        seen.add(sep)
        df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
        if df.shape[1] > 1:
            return df
    return pd.read_csv(path, encoding="utf-8-sig")


def _resolve_table(raw: Any, data_root: Path) -> Path:
    p = Path(str(raw or ""))
    if not str(p):
        return p
    if p.is_file():
        return p.resolve()
    if not p.is_absolute():
        cand = data_root / p
        if cand.is_file():
            return cand.resolve()
        return cand
    return p


def load_clini(path: Path, class_names: Sequence[str], *, sep_hint: Optional[str] = None) -> pd.DataFrame:
    df = _read_table(path, sep_hint=sep_hint)
    cols = {c.strip().lower(): c for c in df.columns}
    pat_col = cols.get("patient") or cols.get("patient_id") or cols.get("sample id")
    lab_col = cols.get("tcga subtype") or cols.get("pam50") or cols.get("subtype")
    if pat_col is None or lab_col is None:
        raise KeyError(f"{path.name}: precisa PATIENT + TCGA Subtype. Colunas: {list(df.columns)[:12]}")
    names = [str(x) for x in class_names]
    out = pd.DataFrame(
        {
            "patient_id": df[pat_col].astype(str).str.strip(),
            "label": df[lab_col].map(normalize_pam50),
        }
    )
    out = out.loc[out["label"].isin(names)].copy()
    out["label_idx"] = out["label"].map({n: i for i, n in enumerate(names)}).astype(int)
    out["site"] = out["patient_id"].map(site_from_patient)
    return out.drop_duplicates("patient_id")


def load_all_clinical(cfg: Cfg) -> tuple[pd.DataFrame, list[dict]]:
    names = list(cfg.get("class_names") or [])
    paths = cfg.get("paths") or {}
    data_root = Path(str(paths.get("data_root") or ""))
    sep_hint = str(paths.get("clini_sep") or ";")
    parts: list[pd.DataFrame] = []
    status: list[dict] = []
    for spec in list(paths.get("cohorts") or []):
        site = str(spec.get("site") or "")
        clini_p = _resolve_table(spec.get("clini"), data_root)
        item: dict[str, Any] = {
            "site": site,
            "clini": str(clini_p),
            "clini_ok": clini_p.is_file(),
        }
        if clini_p.is_file():
            c = load_clini(clini_p, names, sep_hint=sep_hint)
            c["site"] = c["site"].where(c["site"].astype(str) != "", site)
            parts.append(c)
            item["n_clini"] = int(len(c))
        status.append(item)
    clini = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not clini.empty:
        clini = clini.drop_duplicates("patient_id")
    return clini, status


def _existing_dirs(raws: Iterable[Any]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for raw in raws:
        p = Path(str(raw))
        if not p.is_dir():
            continue
        key = str(p.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p.resolve())
    return out


def resolve_cohort_roots(spec: dict, data_root: Path, blocks_subdir: str) -> list[Path]:
    declared = [Path(str(x)) for x in (spec.get("tiles_roots") or [])]
    ts = spec.get("tiles_subdir")
    pack = Path(str(ts)) if ts else data_root / f"TCGA-BRCA-{str(spec.get('site') or '').upper()}-DEEPMED-TILES"
    if not pack.is_absolute():
        pack = data_root / pack
    declared.append(pack / blocks_subdir)
    return _existing_dirs(declared)


def scan_tiles_for_site(roots: Sequence[Path], *, barcode_prefix: str, site: str) -> pd.DataFrame:
    paths: list[str] = []
    pids: list[str] = []
    slides: list[str] = []
    files: list[str] = []
    sites: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    prefix = str(barcode_prefix or f"TCGA-{site}-").upper()
    for root in roots:
        try:
            slide_entries = [e for e in os.scandir(root) if e.is_dir()]
        except OSError:
            continue
        slide_entries.sort(key=lambda e: e.name)
        for slide in progress(slide_entries, desc=f"01 — indexar {site}", leave=True):
            slide_id = slide.name
            pid = patient_id_from_text(slide_id)
            if pid is None or not pid.startswith(prefix):
                continue
            try:
                with os.scandir(slide.path) as it:
                    tile_entries = [
                        (e.name, e.path)
                        for e in it
                        if e.is_file() and Path(e.name).suffix.lower() in _IMG_EXTS
                    ]
            except OSError:
                continue
            # os.scandir devolve a ordem do sistema de ficheiros, que difere
            # entre máquinas e tornaria o manifesto não reprodutível.
            tile_entries.sort(key=lambda t: t[0].lower())
            for name, full in tile_entries:
                key = (pid, slide_id, name.lower())
                if key in seen:
                    continue
                seen.add(key)
                paths.append(full)
                pids.append(pid)
                slides.append(slide_id)
                files.append(name)
                sites.append(site_from_patient(pid) or site)
    return pd.DataFrame(
        {
            "path": paths,
            "patient_id": pids,
            "slide_id": slides,
            "filename": files,
            "site": sites,
        }
    )


def index_tiles(cfg: Cfg) -> tuple[pd.DataFrame, list[dict]]:
    paths = cfg.get("paths") or {}
    data_root = Path(str(paths.get("data_root") or ""))
    blocks_subdir = str(paths.get("blocks_subdir") or "BLOCKS_NORM_MACENKO")
    frames: list[pd.DataFrame] = []
    status: list[dict] = []
    for spec in list(paths.get("cohorts") or []):
        site = str(spec.get("site") or "")
        roots = resolve_cohort_roots(spec, data_root, blocks_subdir)
        scanned = scan_tiles_for_site(
            roots,
            barcode_prefix=str(spec.get("barcode_prefix") or ""),
            site=site,
        )
        status.append(
            {
                "site": site,
                "roots": [str(r) for r in roots],
                "n_tile_files": int(len(scanned)),
                "n_slide_folders": int(scanned["slide_id"].nunique()) if len(scanned) else 0,
                "n_patients_on_disk": int(scanned["patient_id"].nunique()) if len(scanned) else 0,
            }
        )
        if len(scanned):
            frames.append(scanned)
    tiles = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["path", "patient_id", "slide_id", "filename", "site"])
    )
    if len(tiles):
        tiles = tiles.drop_duplicates(["patient_id", "slide_id", "filename"], keep="first")
    return tiles, status


def join_labels(tiles: pd.DataFrame, clini: pd.DataFrame) -> pd.DataFrame:
    if clini.empty:
        raise FileNotFoundError("CLINI A2/E2 ausente — não há PAM50.")
    lab = clini[["patient_id", "label", "label_idx"]].drop_duplicates("patient_id")
    out = tiles.merge(lab, on="patient_id", how="left")
    return out


def _prepare_multiprocessing(cfg: Cfg) -> None:
    import sys

    root = str(project_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    if root not in parts:
        os.environ["PYTHONPATH"] = root + (os.pathsep + pp if pp else "")
    qc = cfg.get("qc") or {}
    omp = str(int(qc.get("omp_num_threads") or 1))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, omp)


def _pool_workers(params: WhiteQcParams, n: int) -> int:
    auto = max(1, (os.cpu_count() or 4) - 1)
    mw = auto if int(params.max_workers) <= 0 else min(int(params.max_workers), auto)
    if n < 32:
        return 1
    return max(1, mw)


def run_white_qc(
    paths: Sequence[str], params: WhiteQcParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Devolve (tissue, white, keep, failed). `failed` marca JPEG ilegível."""
    n = len(paths)
    tissue = np.empty(n, dtype=np.float32)
    white = np.empty(n, dtype=np.float32)
    keep = np.zeros(n, dtype=bool)
    failed = np.zeros(n, dtype=bool)
    if n == 0:
        return tissue, white, keep, failed

    from lib import qc_white_worker as _qcw

    paths_list = [str(p) for p in paths]
    mw = _pool_workers(params, n)
    chunk = max(1, min(int(params.chunksize) or 128, max(1, n // (mw * 4) or 1)))
    initargs = (
        int(params.min_side),
        float(params.white_brightness_threshold),
        float(params.min_tissue_ratio),
        bool(params.use_draft),
    )

    def _fill(it) -> None:
        for i, res in enumerate(it):
            t, w, k = res[0], res[1], res[2]
            tissue[i] = float(t)
            white[i] = float(w)
            keep[i] = bool(k)
            failed[i] = not bool(res[3]) if len(res) > 3 else False

    if mw <= 1:
        _qcw.init_worker(*initargs)
        _fill(progress((_qcw.white_metrics(p) for p in paths_list), total=n, desc="01 — QC branco"))
        return tissue, white, keep, failed

    pool_kw: dict[str, Any] = {
        "max_workers": mw,
        "initializer": _qcw.init_worker,
        "initargs": initargs,
        "max_tasks_per_child": int(params.max_tasks_per_child),
    }

    def _run_pool(ex_class) -> None:
        kw = dict(pool_kw)
        if ex_class is ThreadPoolExecutor:
            kw.pop("max_tasks_per_child", None)
        try:
            pool = ex_class(**kw)
        except TypeError:
            kw.pop("max_tasks_per_child", None)
            pool = ex_class(**kw)
        with pool as ex:
            it = ex.map(_qcw.white_metrics, paths_list, chunksize=chunk)
            _fill(progress(it, total=n, desc="01 — QC branco"))

    try:
        _run_pool(ProcessPoolExecutor)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[QC] ProcessPoolExecutor falhou ({type(exc).__name__}: {exc}). "
            "Reprocessando com ThreadPoolExecutor."
        )
        _run_pool(ThreadPoolExecutor)
    n_failed = int(failed.sum())
    if n_failed:
        print(f"[QC] AVISO: {n_failed:,} tiles ilegíveis (JPEG corrompido/truncado) — tratados como descarte.")
    return tissue, white, apply_keep(tissue, white, params), failed


def legacy_qc_csv_candidates() -> list[Path]:
    root = project_root()
    parent = root.parent
    return [
        root / "results" / "manifests" / "qc" / "tiles_qc.csv",
        parent / "Notebooks_A2E2" / "results_qc" / "tiles_qc.csv",
        parent / "Pipeline - Definitva" / "Notebooks_A2E2" / "results_qc" / "tiles_qc.csv",
    ]


def _legacy_params_ok(params: WhiteQcParams, summary_path: Path) -> bool:
    if not summary_path.is_file():
        return True
    try:
        old = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    wt = float(old.get("white_brightness_threshold") or (old.get("qc_config") or {}).get("white_brightness_threshold") or 230)
    side = int(old.get("qc_min_side") or (old.get("qc_config") or {}).get("min_side") or 128)
    draft = old.get("use_jpeg_draft")
    if draft is None:
        draft = (old.get("qc_config") or {}).get("use_draft", True)
    return (
        abs(wt - float(params.white_brightness_threshold)) < 1e-6
        and int(side) == int(params.min_side)
        and bool(draft) == bool(params.use_draft)
    )


def load_metrics_cache(paths: Sequence[str], params: WhiteQcParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reaproveita tissue/white por path. hit=False onde falta cache."""
    n = len(paths)
    tissue = np.zeros(n, dtype=np.float32)
    white = np.ones(n, dtype=np.float32)
    hit = np.zeros(n, dtype=bool)
    keys = [_norm_path(p) for p in paths]
    wanted = pd.DataFrame({"_key": keys, "_i": np.arange(n)})

    for csv_p in legacy_qc_csv_candidates():
        if not csv_p.is_file():
            continue
        if not _legacy_params_ok(params, csv_p.parent / "qc_summary.json"):
            continue
        try:
            df = pd.read_csv(csv_p, usecols=["path", "tissue_ratio", "white_ratio"])
        except Exception:
            continue
        df = df.drop_duplicates("path", keep="last")
        df["_key"] = df["path"].map(_norm_path)
        merged = wanted.merge(df[["_key", "tissue_ratio", "white_ratio"]], on="_key", how="left")
        ok = merged["tissue_ratio"].notna().to_numpy()
        if not ok.any():
            continue
        idx = merged.loc[ok, "_i"].to_numpy(dtype=int)
        tissue[idx] = merged.loc[ok, "tissue_ratio"].to_numpy(dtype=np.float32)
        white[idx] = merged.loc[ok, "white_ratio"].to_numpy(dtype=np.float32)
        hit[idx] = True
        n_hit = int(hit.sum())
        print(f"[QC] cache {csv_p.name}: {n_hit}/{n} tiles reaproveitados")
        if bool(hit.all()):
            break
        wanted = pd.DataFrame({"_key": [keys[i] for i in range(n) if not hit[i]], "_i": np.flatnonzero(~hit)})
    return tissue, white, hit


def apply_keep(tissue: np.ndarray, white: np.ndarray, params: WhiteQcParams) -> np.ndarray:
    """Keep se tissue_ratio ≥ min_tissue_ratio (white = 1 − tecido)."""
    _ = white, params.max_white_ratio
    return np.asarray(tissue) >= float(params.min_tissue_ratio)


def score_tiles(
    paths: Sequence[str],
    params: WhiteQcParams,
    *,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Devolve (tissue, white, keep, n_cached, n_failed)."""
    n = len(paths)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, np.zeros(0, dtype=bool), 0, 0
    if force:
        t, w, k, failed = run_white_qc(paths, params)
        return t, w, apply_keep(t, w, params), 0, int(failed.sum())
    tissue, white, hit = load_metrics_cache(paths, params)
    n_cached = int(hit.sum())
    n_failed = 0
    if not bool(hit.all()):
        todo = np.flatnonzero(~hit)
        print(f"[QC] a calcular: {len(todo)} tiles (cache {n_cached}/{n})")
        t_new, w_new, _k, failed = run_white_qc([paths[i] for i in todo], params)
        tissue[todo] = t_new
        white[todo] = w_new
        n_failed = int(failed.sum())
    keep = apply_keep(tissue, white, params)
    return tissue, white, keep, n_cached, n_failed


def _preview_rgb(path: str, params: WhiteQcParams) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            if params.use_draft and params.min_side > 0:
                im.draft("RGB", (params.min_side, params.min_side))
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) > params.min_side * 2:
                im = im.resize((params.min_side, params.min_side), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def _overlay_nao_tecido(rgb_u8: np.ndarray, white_th: float, alpha: float = 0.45) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    nao_tecido = luma >= (float(white_th) / 255.0)
    green = np.array([0.05, 0.92, 0.12], dtype=np.float32)
    out = rgb.copy()
    for c in range(3):
        out[:, :, c] = np.where(nao_tecido, (1.0 - alpha) * rgb[:, :, c] + alpha * green[c], rgb[:, :, c])
    return np.clip(out, 0.0, 1.0)


def _pick_diverse(df: pd.DataFrame, mask: np.ndarray, n: int, high: bool) -> list[int]:
    """Extremos de tecido, tentando cobrir A2 e E2."""
    tissue = df["tissue_ratio"].to_numpy(dtype=np.float32)
    sites = df["site"].astype(str).to_numpy()
    picked: list[int] = []
    used: set[int] = set()
    uniq = [s for s in ("A2", "E2") if s in set(sites[mask])]
    if not uniq:
        uniq = sorted(set(sites[mask]))
    per = max(1, n // max(1, len(uniq)))
    for site in uniq:
        idx = np.flatnonzero(mask & (sites == site))
        for i in _pick(idx, tissue, per, high):
            if i not in used:
                used.add(i)
                picked.append(i)
    for i in _pick(np.flatnonzero(mask), tissue, n + 8, high):
        if i in used:
            continue
        used.add(i)
        picked.append(i)
        if len(picked) >= n:
            break
    return picked[:n]


def _pick(idx: np.ndarray, scores: np.ndarray, n: int, high: bool) -> list[int]:
    if len(idx) == 0 or n <= 0:
        return []
    if len(idx) <= n:
        return [int(i) for i in idx]
    order = idx[np.argsort(-scores[idx] if high else scores[idx])]
    return [int(i) for i in order[:n]]


def _example_records(df: pd.DataFrame, indices: Sequence[int]) -> list[dict]:
    rows = []
    for i in indices:
        r = df.iloc[int(i)]
        rows.append(
            {
                "path": str(r["path"]),
                "site": str(r.get("site", "")),
                "patient_id": str(r.get("patient_id", "")),
                "slide_id": str(r.get("slide_id", "")),
                "tissue_ratio": round(float(r["tissue_ratio"]), 4),
                "white_ratio": round(float(r["white_ratio"]), 4),
                "label": None if pd.isna(r.get("label")) else str(r.get("label")),
            }
        )
    return rows


def save_qc_figures(
    df: pd.DataFrame,
    params: WhiteQcParams,
    out_dir: Path,
    *,
    n_each: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tissue = df["tissue_ratio"].to_numpy(dtype=np.float32)
    white = df["white_ratio"].to_numpy(dtype=np.float32)
    keep = df["keep"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].hist(tissue, bins=50, color="#3b6d9a", edgecolor="none")
    axes[0].axvline(params.min_tissue_ratio, color="#b33", ls="--", lw=1.2, label=f"limiar {params.min_tissue_ratio:.0%}")
    axes[0].set_title("tissue_ratio = 1 − % branco")
    axes[0].set_xlabel("fração de tecido")
    axes[0].set_ylabel("tiles")
    axes[0].legend(fontsize=8)
    axes[1].hist(white, bins=50, color="#6a6a6a", edgecolor="none")
    axes[1].axvline(params.max_white_ratio, color="#b33", ls="--", lw=1.2, label=f"máx. branco {params.max_white_ratio:.0%}")
    axes[1].set_title(f"white_ratio (luma ≥ {int(params.white_brightness_threshold)})")
    axes[1].set_xlabel("fração branca")
    axes[1].legend(fontsize=8)
    fig.suptitle("QC A2∪E2 — distribuição após a varredura", fontsize=11)
    fig.tight_layout()
    hist_path = out_dir / "qc_hist_tissue_white.png"
    fig.savefig(hist_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    keep_i = _pick_diverse(df, keep, n_each, True)
    drop_i = _pick_diverse(df, ~keep, n_each, False)
    ncols = max(len(keep_i), len(drop_i), 1)
    fig, axes = plt.subplots(2, ncols, figsize=(2.7 * ncols, 5.6), constrained_layout=True)
    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    def _row(row: int, indices: list[int], ylabel: str) -> None:
        for col in range(ncols):
            ax = axes[row, col]
            if col >= len(indices):
                ax.set_axis_off()
                continue
            i = indices[col]
            rgb = _preview_rgb(str(df.iloc[i]["path"]), params)
            if rgb is None:
                ax.set_axis_off()
                continue
            ax.imshow(_overlay_nao_tecido(rgb, params.white_brightness_threshold))
            site = str(df.iloc[i].get("site", ""))
            ax.set_title(
                f"{site} | t={tissue[i]*100:.0f}% w={white[i]*100:.0f}%\n{str(df.iloc[i]['slide_id'])[:22]}",
                fontsize=7,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(ylabel, fontsize=9)

    _row(0, keep_i, f"MANTIDOS\n(≥ {params.min_tissue_ratio:.0%})")
    _row(1, drop_i, f"DESCARTADOS\n(< {params.min_tissue_ratio:.0%})")
    fig.suptitle("Amostras QC — verde = sem tecido (luma >= limiar)", fontsize=11)
    samples_path = out_dir / "qc_samples_keep_drop.png"
    fig.savefig(samples_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return {
        "hist_path": str(hist_path),
        "samples_path": str(samples_path),
        "examples_keep": _example_records(df, keep_i),
        "examples_drop": _example_records(df, drop_i),
    }


def _counts_by(df: pd.DataFrame, col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if col not in df.columns:
        return out
    for key, sub in df.groupby(df[col].astype(str), dropna=False):
        n_in = int(len(sub))
        n_keep = int(sub["keep"].astype(bool).sum())
        out[str(key)] = {
            "n_in": n_in,
            "n_keep": n_keep,
            "n_drop": n_in - n_keep,
            "keep_pct": round(100.0 * n_keep / max(1, n_in), 2),
        }
    return out


def _stdio_utf8() -> None:
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def print_qc_report(summary: dict) -> None:
    p = summary.get("qc_config") or {}
    print("=" * 64)
    print("01 - QC DE TECIDO (pixels brancos)")
    print("=" * 64)
    print(
        f"Filtro     : tecido >= {float(p.get('min_tissue_ratio', 0.8)):.0%}  "
        f"(branco = luma >= {int(p.get('white_brightness_threshold', 230))})"
    )
    print(
        f"Draft JPEG : {p.get('min_side')} px | workers={p.get('max_workers')} | "
        f"chunksize={p.get('chunksize')}"
    )
    print(
        f"Indexados  : {summary.get('n_in'):,} tiles | "
        f"{summary.get('n_slides'):,} laminas | "
        f"{summary.get('n_patients'):,} pacientes"
    )
    print(f"Com PAM50  : {summary.get('n_labeled'):,}")
    print(
        f"Mantidos   : {summary.get('n_keep'):,} ({summary.get('keep_pct')}%)"
    )
    print(
        f"Descartados: {summary.get('n_drop'):,} "
        f"({round(100.0 - float(summary.get('keep_pct') or 0), 2)}%)"
    )
    if summary.get("n_cached"):
        print(f"Cache      : {summary['n_cached']:,} tiles reaproveitados")
    n_failed = int(summary.get("n_failed_read") or 0)
    print(f"Ilegiveis  : {n_failed:,} tiles (JPEG corrompido/truncado)")
    if summary.get("by_site"):
        print("\nPor sitio (A2/E2)")
        for site, row in summary["by_site"].items():
            print(f"  {site:4} {row['n_keep']:>8,} / {row['n_in']:<8,}  ({row['keep_pct']:.2f}%)")
    if summary.get("by_label_keep"):
        print("\nPor PAM50 (tiles mantidos)")
        for lab, n in summary["by_label_keep"].items():
            print(f"  {lab:12} {n:>8,}")
    print(
        f"\nPacientes com >=1 tile mantido: {summary.get('n_patients_keep')} / {summary.get('n_patients')}"
    )
    print(
        f"Laminas com >=1 tile mantido  : {summary.get('n_slides_keep')} / {summary.get('n_slides')}"
    )
    if summary.get("examples_keep"):
        print("\nExemplos mantidos")
        for ex in summary["examples_keep"]:
            print(
                f"  t={ex['tissue_ratio']:.2f} w={ex['white_ratio']:.2f}  "
                f"{ex['site']} {ex['patient_id']}  {Path(ex['path']).name[:48]}"
            )
    if summary.get("examples_drop"):
        print("\nExemplos descartados")
        for ex in summary["examples_drop"]:
            print(
                f"  t={ex['tissue_ratio']:.2f} w={ex['white_ratio']:.2f}  "
                f"{ex['site']} {ex['patient_id']}  {Path(ex['path']).name[:48]}"
            )
    if summary.get("samples_path"):
        print(f"\nAmostras   : {summary['samples_path']}")
    if summary.get("hist_path"):
        print(f"Histograma : {summary['hist_path']}")
    if summary.get("manifest_qc_path"):
        print(f"Manifest QC: {summary['manifest_qc_path']}")
    print("=" * 64)


def _by_label_keep(df: pd.DataFrame) -> dict[str, int]:
    kept = df.loc[df["keep"].astype(bool) & df["label"].notna()]
    if kept.empty:
        return {}
    return {str(k): int(v) for k, v in kept["label"].value_counts().sort_index().items()}


def _reuse_finished(cfg: Cfg, params: WhiteQcParams) -> Optional[Cfg]:
    man_qc = resolve(cfg, "qc_manifest")
    qc_dir = resolve(cfg, "results") / "manifests" / "qc"
    summary_path = qc_dir / "qc_summary.json"
    samples_path = qc_dir / "qc_samples_keep_drop.png"
    if not (man_qc.is_file() and summary_path.is_file() and samples_path.is_file()):
        return None
    try:
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    cfg_old = prev.get("qc_config") or {}
    if prev.get("metrics_tag") != params.metrics_tag():
        return None
    if abs(float(cfg_old.get("min_tissue_ratio") or -1) - params.min_tissue_ratio) > 1e-9:
        return None
    if not prev.get("ok"):
        return None
    prev.setdefault("samples_path", str(samples_path))
    hist = qc_dir / "qc_hist_tissue_white.png"
    if hist.is_file():
        prev.setdefault("hist_path", str(hist))
    prev.setdefault("manifest_qc_path", str(man_qc))
    prev.setdefault("qc_dir", str(qc_dir))
    print("[QC] reusando resultados já gravados em results/manifests/")
    with progress(total=1, desc="01 — QC (cache)") as pbar:
        print_qc_report(prev)
        pbar.update(1)
    return prev


def run_qc(cfg: Cfg, *, force: bool = False) -> Cfg:
    """Indexa tiles DeepMED, aplica QC por pixels brancos e grava o manifesto.

    Entrada: paths.data_root + cohorts (CLINI + BLOCKS_NORM_MACENKO).
    Saída: results/manifests/tiles_manifest.csv e tiles_manifest_qc.csv.
    """
    params = params_from_cfg(cfg)
    _stdio_utf8()
    _prepare_multiprocessing(cfg)
    qc_cfg = cfg.get("qc") or {}

    if not force:
        reused = _reuse_finished(cfg, params)
        if reused is not None:
            return reused

    etapa = progress(total=4, desc="01 — QC de tecido")
    try:
        clini, clini_status = load_all_clinical(cfg)
        tiles, scan_status = index_tiles(cfg)
        if tiles.empty:
            raise FileNotFoundError(
                "Nenhum tile JPG encontrado. Confirme paths.data_root e as pastas BLOCKS_NORM_MACENKO."
            )

        scored = join_labels(tiles, clini)
        sites_present = set(scored["site"].astype(str).str.upper())
        required = {"A2", "E2"}
        missing_sites = sorted(required - sites_present)
        if missing_sites and bool(qc_cfg.get("require_all_sites", True)):
            raise FileNotFoundError(f"Faltam tiles dos sítios {missing_sites}. Download incompleto?")

        n_labeled = int(scored["label"].notna().sum())
        if n_labeled == 0:
            raise FileNotFoundError("Nenhum tile com PAM50 após o join com CLINI.")
        etapa.update(1)

        tissue, white, keep, n_cached, n_failed = score_tiles(
            scored["path"].astype(str).tolist(),
            params,
            force=force,
        )
        scored = scored.copy()
        scored["tissue_ratio"] = tissue
        scored["white_ratio"] = white
        scored["keep"] = keep.astype(bool)
        etapa.update(1)

        n_in = int(len(scored))
        n_keep = int(scored["keep"].sum())
        n_drop = n_in - n_keep
        if n_keep == 0:
            raise RuntimeError("QC não reteve nenhum tile (tecido >= 80%).")

        out_dir = resolve(cfg, "results") / "manifests" / "qc"
        out_dir.mkdir(parents=True, exist_ok=True)
        man_all = resolve(cfg, "tiles_manifest")
        man_qc = resolve(cfg, "qc_manifest")
        man_all.parent.mkdir(parents=True, exist_ok=True)

        labeled = scored.loc[scored["label"].notna()].copy()
        cols_all = [c for c in MANIFEST_COLS + ["keep"] if c in scored.columns]
        labeled.loc[:, cols_all].to_csv(man_all, index=False, encoding="utf-8-sig")

        kept = scored.loc[scored["keep"] & scored["label"].notna()].copy()
        cols_qc = [c for c in MANIFEST_COLS if c in kept.columns]
        kept.loc[:, cols_qc].to_csv(man_qc, index=False, encoding="utf-8-sig")

        cache_csv = out_dir / "tiles_qc.csv"
        dump = scored.loc[:, [c for c in ["path", "site", "patient_id", "slide_id", "tissue_ratio", "white_ratio", "keep", "label"] if c in scored.columns]].copy()
        dump["keep"] = dump["keep"].astype(int)
        dump["tissue_ratio"] = dump["tissue_ratio"].astype(float).round(6)
        dump["white_ratio"] = dump["white_ratio"].astype(float).round(6)
        dump.to_csv(cache_csv, index=False, encoding="utf-8-sig")
        etapa.update(1)

        figs = save_qc_figures(scored, params, out_dir, n_each=int(params.n_samples))

        by_site = _counts_by(scored, "site")
        by_label = _counts_by(scored.loc[scored["label"].notna()].copy(), "label")
        by_site_df = pd.DataFrame([{"site": k, **v} for k, v in by_site.items()]).sort_values("site")
        by_label_df = pd.DataFrame([{"label": k, **v} for k, v in by_label.items()]).sort_values("label")
        by_site_df.to_csv(out_dir / "qc_by_site.csv", index=False, encoding="utf-8-sig")
        by_label_df.to_csv(out_dir / "qc_by_label.csv", index=False, encoding="utf-8-sig")

        slide_qc = (
            scored.groupby(["site", "patient_id", "slide_id"], as_index=False)
            .agg(n_in=("keep", "size"), n_keep=("keep", "sum"), tissue_mean=("tissue_ratio", "mean"))
        )
        slide_qc["keep_pct"] = 100.0 * slide_qc["n_keep"] / slide_qc["n_in"].clip(lower=1)
        slide_qc.to_csv(out_dir / "qc_by_slide.csv", index=False, encoding="utf-8-sig")

        n_patients = int(scored["patient_id"].nunique())
        n_slides = int(scored["slide_id"].nunique())
        n_patients_keep = int(scored.loc[scored["keep"], "patient_id"].nunique())
        n_slides_keep = int(scored.loc[scored["keep"], "slide_id"].nunique())

        summary = {
            "ok": True,
            "status": "ok",
            "stage": "01",
            "qc_config": asdict(params),
            "metrics_tag": params.metrics_tag(),
            "n_in": n_in,
            "n_keep": n_keep,
            "n_drop": n_drop,
            "n_keep_labeled": int(len(kept)),
            "n_labeled": n_labeled,
            "n_unlabeled": int(n_in - n_labeled),
            "keep_pct": round(100.0 * n_keep / max(1, n_in), 2),
            "n_cached": n_cached,
            "n_failed_read": int(n_failed),
            "n_patients": n_patients,
            "n_slides": n_slides,
            "n_patients_keep": n_patients_keep,
            "n_slides_keep": n_slides_keep,
            "by_site": by_site,
            "by_label": by_label,
            "by_label_keep": _by_label_keep(scored),
            "scan": scan_status,
            "clini": clini_status,
            "missing_sites": missing_sites,
            "manifest_path": str(man_all),
            "manifest_qc_path": str(man_qc),
            "cache_path": str(cache_csv),
            "qc_dir": str(out_dir),
            **figs,
        }
        json_safe = dict(summary)
        summary_path = out_dir / "qc_summary.json"
        summary_path.write_text(json.dumps(json_safe, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        summary["summary_path"] = str(summary_path)
        etapa.update(1)
        print_qc_report(summary)
        return summary
    finally:
        etapa.close()
