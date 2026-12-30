"""Etapa 07 — Venn 2⁴ + certeza 3–4 CNNs + Grad-CAM por PAM50 + embeddings (só inferência)."""

from __future__ import annotations

import hashlib
import json
import re
import types
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from lib.aggregate import pred_csv_map
from lib.common import apply_torch_runtime, progress, project_root
from lib.datasets import build_transforms, make_loader
from lib.engine import OOF_PRED_NAME, get_device
from lib.models import gradcam_target_layer, is_frozen_probe, normalize_model_key, short_class_names
from lib.split import PROTOCOL_CV, split_protocol
from lib.train_cnn import load_trained_model
from lib.train_probe import load_probe

Cfg = dict[str, Any]
CNN_ORDER = ["resnet50", "efficientnet_b3", "densenet161", "vgg19"]
CERTAINTY_GROUPS = ("ge3", "discord", "none")
_COORD = re.compile(r"_\((\d+),(\d+)\)\.")


def all_masks(n: int = 4) -> list[str]:
    return [format(i, f"0{n}b") for i in range(2**n)]


def align_ok_tables(pred_by_model: dict[str, pd.DataFrame], model_order: Sequence[str]) -> pd.DataFrame:
    base = None
    for mk in model_order:
        df = pred_by_model[mk].copy()
        df["_join"] = df["path"].astype(str)
        df[f"ok_{mk}"] = (df["y_pred"].astype(int) == df["y_true"].astype(int)).astype(int)
        df[f"pred_{mk}"] = df["y_pred"].astype(int)
        has_fold = "fold" in df.columns
        if base is None:
            keep = ["_join", "path", "patient_id", "y_true", f"ok_{mk}", f"pred_{mk}"]
            if has_fold:
                keep.append("fold")
            base = df[keep]
        else:
            cols = ["_join", f"ok_{mk}", f"pred_{mk}"]
            if has_fold and "fold" in base.columns:
                cols.append("fold")
            base = base.merge(df[cols], on="_join", how="inner", suffixes=("", f"_{mk}"))
            other = f"fold_{mk}"
            if other in base.columns:
                # Todos os modelos têm de vir do mesmo folds.csv; se não vierem,
                # o Grad-CAM carregaria o checkpoint do fold errado.
                if not base["fold"].astype(int).equals(base[other].astype(int)):
                    raise ValueError(
                        f"{mk}: coluna fold divergente do primeiro modelo — os OOF "
                        "foram gerados com folds.csv diferentes. Re-rode a etapa 04."
                    )
                base = base.drop(columns=[other])
    assert base is not None
    bits = [base[f"ok_{m}"].astype(int).astype(str) for m in model_order]
    mask = bits[0]
    for b in bits[1:]:
        mask = mask + b
    base["mask"] = mask
    return base.drop(columns=["_join"])


def region_counts(df: pd.DataFrame, model_order: Sequence[str]) -> pd.DataFrame:
    n = len(model_order)
    masks = all_masks(n)
    total = max(1, len(df))
    vc = df["mask"].value_counts()
    rows = []
    for m in masks:
        cnt = int(vc.get(m, 0))
        rows.append({"mask": m, "n": cnt, "pct": round(100.0 * cnt / total, 4), "n_correct_bits": sum(int(x) for x in m)})
    out = pd.DataFrame(rows)
    if int(out["n"].sum()) != len(df):
        raise AssertionError("16 regiões não somam N")
    return out


def family_quotient(df: pd.DataFrame, *, cnn_order: Sequence[str], phikon_col: str = "ok_phikon") -> pd.DataFrame:
    cnn_ok = df[[f"ok_{m}" for m in cnn_order]].max(axis=1).astype(int)
    ph_ok = df[phikon_col].astype(int)
    lab = []
    for a, b in zip(cnn_ok.tolist(), ph_ok.tolist()):
        if a == 0 and b == 0:
            lab.append("neither")
        elif a == 1 and b == 0:
            lab.append("imagenet_only")
        elif a == 0 and b == 1:
            lab.append("phikon_only")
        else:
            lab.append("both")
    out = df.copy()
    out["family_region"] = lab
    return out


def attach_phikon(aligned: pd.DataFrame, ph_df: pd.DataFrame) -> pd.DataFrame:
    p = ph_df.copy()
    p["_join"] = p["path"].astype(str)
    p["ok_phikon"] = (p["y_pred"].astype(int) == p["y_true"].astype(int)).astype(int)
    p["pred_phikon"] = p["y_pred"].astype(int)
    out = aligned.copy()
    out["_join"] = out["path"].astype(str)
    out = out.merge(p[["_join", "ok_phikon", "pred_phikon"]], on="_join", how="inner")
    return out.drop(columns=["_join"])


def family_summary(df: pd.DataFrame) -> pd.DataFrame:
    order = ["neither", "imagenet_only", "phikon_only", "both"]
    vc = df["family_region"].value_counts()
    n = max(1, len(df))
    rows = [{"region": k, "n": int(vc.get(k, 0)), "pct": round(100.0 * int(vc.get(k, 0)) / n, 4)} for k in order]
    out = pd.DataFrame(rows)
    if int(out["n"].sum()) != len(df):
        raise AssertionError("quociente família não soma N")
    return out


# -----------------------------------------------------------------------------
# Consenso entre modelos — figuras e estatísticas pedidas pela banca do TCC 1
# -----------------------------------------------------------------------------
# As contagens das 16 regiões já saíam em CSV. Faltavam o diagrama de Venn, a
# leitura em UpSet (mesmo conteúdo, legível com 4 conjuntos), o índice de
# Jaccard e o kappa de Cohen par a par.
#
# Convenção de bits: o bit mais à esquerda da máscara é o PRIMEIRO modelo de
# `model_order`. Um bit em 1 significa "esta rede acertou este tile".
# A região "0000" (nenhuma rede acertou) não tem lugar dentro do Venn e é
# anotada fora do desenho.
# -----------------------------------------------------------------------------

# Layout clássico de Venn com 4 elipses: (cx, cy, largura, altura, ângulo).
_VENN4_ELLIPSES = (
    (0.350, 0.400, 0.72, 0.45, 140.0),
    (0.450, 0.500, 0.72, 0.45, 140.0),
    (0.544, 0.500, 0.72, 0.45, 40.0),
    (0.644, 0.400, 0.72, 0.45, 40.0),
)
_VENN4_SET_LABEL_POS = ((0.13, 0.18), (0.18, 0.83), (0.82, 0.83), (0.87, 0.18))
_VENN4_REGION_POS = {
    "0001": (0.85, 0.42),
    "0010": (0.68, 0.72),
    "0011": (0.77, 0.59),
    "0100": (0.32, 0.72),
    "0101": (0.71, 0.30),
    "0110": (0.50, 0.66),
    "0111": (0.65, 0.50),
    "1000": (0.14, 0.42),
    "1001": (0.50, 0.17),
    "1010": (0.29, 0.30),
    "1011": (0.39, 0.24),
    "1100": (0.23, 0.59),
    "1101": (0.61, 0.24),
    "1110": (0.35, 0.50),
    "1111": (0.50, 0.38),
}
_VENN_COLORS = ("#4e79a7", "#f28e2b", "#59a14f", "#b07aa1")


def _short_model(name: str) -> str:
    return {
        "resnet50": "ResNet50",
        "efficientnet_b3": "Eff-B3",
        "densenet161": "DenseNet161",
        "vgg19": "VGG19",
        "phikon": "Phikon",
    }.get(str(name), str(name))


def agreement_matrices(
    df: pd.DataFrame, model_order: Sequence[str], *, include_phikon: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jaccard dos conjuntos de acerto e kappa de Cohen das classes preditas.

    Jaccard mede sobreposição de *acertos* (|A∩B| / |A∪B|); kappa mede
    concordância das *predições* nas 5 classes, descontando o acaso — duas
    redes podem concordar muito e acertar pouco, e o par de métricas separa
    esses dois efeitos.
    """
    from sklearn.metrics import cohen_kappa_score

    keys = list(model_order)
    if include_phikon and "ok_phikon" in df.columns:
        keys = keys + ["phikon"]
    keys = [k for k in keys if f"ok_{k}" in df.columns]
    ok = {k: df[f"ok_{k}"].astype(bool).to_numpy() for k in keys}

    jac = pd.DataFrame(index=keys, columns=keys, dtype=float)
    kap = pd.DataFrame(index=keys, columns=keys, dtype=float)
    for a in keys:
        for b in keys:
            union = int((ok[a] | ok[b]).sum())
            jac.loc[a, b] = 1.0 if union == 0 else float((ok[a] & ok[b]).sum()) / float(union)
            if a == b:
                kap.loc[a, b] = 1.0
            elif f"pred_{a}" in df.columns and f"pred_{b}" in df.columns:
                kap.loc[a, b] = float(
                    cohen_kappa_score(df[f"pred_{a}"].astype(int), df[f"pred_{b}"].astype(int))
                )
            else:
                kap.loc[a, b] = float("nan")
    return jac.astype(float), kap.astype(float)


def save_venn4_figure(counts: pd.DataFrame, model_order: Sequence[str], out_path: Path) -> Path:
    """Venn de 4 conjuntos com a contagem de tiles em cada uma das 15 regiões."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    n_by_mask = {str(r["mask"]): int(r["n"]) for _, r in counts.iterrows()}
    total = int(counts["n"].sum())
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_axis_off()

    for (cx, cy, w, h, ang), color in zip(_VENN4_ELLIPSES, _VENN_COLORS):
        ax.add_patch(
            Ellipse((cx, cy), w, h, angle=ang, facecolor=color, alpha=0.28, edgecolor=color, lw=1.6)
        )
    for (x, y), color, name in zip(_VENN4_SET_LABEL_POS, _VENN_COLORS, model_order):
        ax.text(x, y, _short_model(name), ha="center", va="center", fontsize=10, color=color, fontweight="bold")

    for mask, (x, y) in _VENN4_REGION_POS.items():
        n = n_by_mask.get(mask, 0)
        pct = 100.0 * n / max(1, total)
        ax.text(x, y, f"{n:,}\n{pct:.1f}%", ha="center", va="center", fontsize=7.5)

    none_n = n_by_mask.get("0" * len(list(model_order)), 0)
    ax.text(
        0.5,
        0.03,
        f"nenhuma rede acertou (região 0000, fora do diagrama): {none_n:,} tiles "
        f"({100.0 * none_n / max(1, total):.1f}%)   ·   total = {total:,}",
        ha="center",
        va="center",
        fontsize=8,
        color="#444",
    )
    ax.set_title("Consenso entre as 4 CNNs — 16 regiões (acerto por tile)", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_upset_figure(
    counts: pd.DataFrame, model_order: Sequence[str], out_path: Path, *, top: int = 16
) -> Path:
    """UpSet: barras das regiões + matriz de pontos das redes participantes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(model_order)
    df = counts.copy()
    df["mask"] = df["mask"].astype(str)
    df = df.loc[df["n"] > 0].sort_values("n", ascending=False).head(int(top))
    if df.empty:
        df = counts.copy().head(1)
    masks = df["mask"].tolist()
    vals = df["n"].astype(int).tolist()
    total = int(counts["n"].sum())

    fig, (ax_bar, ax_dot) = plt.subplots(
        2,
        1,
        figsize=(max(7.0, 0.62 * len(masks) + 2.4), 6.2),
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.05},
        sharex=True,
    )
    xs = np.arange(len(masks))
    ax_bar.bar(xs, vals, color="#4e79a7", width=0.62)
    for x, v in zip(xs, vals):
        ax_bar.text(x, v, f"{v:,}\n{100.0 * v / max(1, total):.1f}%", ha="center", va="bottom", fontsize=7)
    ax_bar.set_ylabel("tiles na região")
    ax_bar.set_ylim(0, max(vals) * 1.22 if vals else 1)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.set_title("UpSet — regiões de consenso das 4 CNNs (ordenadas por tamanho)", fontsize=11)

    for row, key in enumerate(keys):
        y = len(keys) - 1 - row
        ax_dot.axhline(y, color="#eee", lw=6, zorder=0)
        for x, mask in enumerate(masks):
            on = row < len(mask) and mask[row] == "1"
            ax_dot.plot(x, y, "o", ms=8, color="#333" if on else "#d7d7d7", zorder=2)
    for x, mask in enumerate(masks):
        rows_on = [len(keys) - 1 - r for r in range(len(keys)) if r < len(mask) and mask[r] == "1"]
        if len(rows_on) > 1:
            ax_dot.plot([x, x], [min(rows_on), max(rows_on)], color="#333", lw=1.6, zorder=1)
    ax_dot.set_yticks(range(len(keys)))
    ax_dot.set_yticklabels([_short_model(k) for k in reversed(keys)], fontsize=9)
    ax_dot.set_ylim(-0.6, len(keys) - 0.4)
    ax_dot.set_xticks(xs)
    ax_dot.set_xticklabels(masks, rotation=90, fontsize=7)
    ax_dot.set_xlabel("máscara de acerto (bit = rede acertou o tile)")
    ax_dot.spines[["top", "right", "left"]].set_visible(False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_family_venn2_figure(summary: pd.DataFrame, out_path: Path) -> Path:
    """Venn de 2 conjuntos: família ImageNet (qualquer CNN) vs Phikon."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    n = {str(r["region"]): int(r["n"]) for _, r in summary.iterrows()}
    total = max(1, int(summary["n"].sum()))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.add_patch(Circle((0.40, 0.52), 0.26, facecolor=_VENN_COLORS[0], alpha=0.30, edgecolor=_VENN_COLORS[0], lw=1.6))
    ax.add_patch(Circle((0.60, 0.52), 0.26, facecolor=_VENN_COLORS[2], alpha=0.30, edgecolor=_VENN_COLORS[2], lw=1.6))
    ax.text(0.26, 0.86, "ImageNet (≥1 CNN)", ha="center", fontsize=10, color=_VENN_COLORS[0], fontweight="bold")
    ax.text(0.76, 0.86, "Phikon", ha="center", fontsize=10, color=_VENN_COLORS[2], fontweight="bold")

    def _lab(x, key):
        v = n.get(key, 0)
        ax.text(x, 0.52, f"{v:,}\n{100.0 * v / total:.1f}%", ha="center", va="center", fontsize=9)

    _lab(0.28, "imagenet_only")
    _lab(0.50, "both")
    _lab(0.72, "phikon_only")
    nei = n.get("neither", 0)
    ax.text(
        0.5,
        0.10,
        f"nenhum acertou: {nei:,} ({100.0 * nei / total:.1f}%)   ·   total = {total:,}",
        ha="center",
        fontsize=8,
        color="#444",
    )
    ax.set_title("Acerto por tile — família ImageNet vs Phikon", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_agreement_heatmaps(jac: pd.DataFrame, kap: pd.DataFrame, out_path: Path) -> Path:
    """Dois mapas de calor lado a lado: Jaccard de acertos e kappa de Cohen."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for ax, mat, title, cmap, vmin in (
        (axes[0], jac, "Jaccard dos acertos", "Blues", 0.0),
        (axes[1], kap, "Kappa de Cohen (predições)", "PuOr", -1.0),
    ):
        labels = [_short_model(k) for k in mat.index]
        arr = mat.to_numpy(dtype=float)
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=1.0)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Concordância entre modelos no split de teste (nível de tile)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _label_of(y: int, class_names: Sequence[str]) -> str:
    names = list(class_names)
    i = int(y)
    if 0 <= i < len(names):
        return str(names[i])
    return str(i)


def attach_certainty(
    df: pd.DataFrame,
    cnn_order: Sequence[str],
    *,
    min_correct: int = 3,
    class_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """n_correct_bits, certainty_group (ge3 / discord / none) e consensus das 4 CNNs."""
    out = df.copy()
    out["n_correct_bits"] = out["mask"].astype(str).map(lambda m: sum(int(c) for c in str(m) if c in "01"))
    pred_cols = [f"pred_{m}" for m in cnn_order if f"pred_{m}" in out.columns]
    if len(pred_cols) != len(list(cnn_order)):
        missing = [m for m in cnn_order if f"pred_{m}" not in out.columns]
        raise KeyError(f"faltam pred_* para consensus: {missing}")
    out["consensus"] = (out[pred_cols].nunique(axis=1) == 1).astype(int)
    thr = int(min_correct)
    bits = out["n_correct_bits"].astype(int)
    group = np.full(len(out), "discord", dtype=object)
    group[bits.to_numpy() >= thr] = "ge3"
    group[bits.to_numpy() <= 0] = "none"
    out["certainty_group"] = group
    names = list(class_names or [])
    if names:
        out["label"] = out["y_true"].map(lambda i: _label_of(i, names))
    elif "label" not in out.columns:
        out["label"] = out["y_true"].astype(str)
    return out


def certainty_counts(df: pd.DataFrame, class_names: Sequence[str] | None = None) -> pd.DataFrame:
    """Tabela grupo × PAM50 (n por célula + total do grupo)."""
    names = list(class_names) if class_names else (
        list(df["label"].astype(str).unique()) if "label" in df.columns else []
    )
    label_col = "label" if "label" in df.columns else "y_true"
    n_all = max(1, len(df))
    rows = []
    seen = set()
    order = [g for g in CERTAINTY_GROUPS if g in set(df["certainty_group"].astype(str))]
    extra = [g for g in df["certainty_group"].astype(str).unique() if g not in CERTAINTY_GROUPS]
    for g in list(order) + extra:
        sub = df.loc[df["certainty_group"].astype(str) == str(g)]
        row: dict[str, Any] = {
            "certainty_group": str(g),
            "n": int(len(sub)),
            "pct": round(100.0 * len(sub) / n_all, 4),
        }
        if names:
            for lab in names:
                row[str(lab)] = int((sub[label_col].astype(str) == str(lab)).sum())
        rows.append(row)
        seen.add(str(g))
    out = pd.DataFrame(rows)
    if int(out["n"].sum()) != len(df):
        raise AssertionError("contagens de certeza não somam N")
    return out


def parse_xy(path: str):
    m = _COORD.search(str(path).replace("\\", "/"))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def find_slide_thumb(slide_id: str, tile_path: str) -> Optional[Path]:
    sid = str(slide_id or "").strip()
    tile = Path(str(tile_path).replace("\\", "/"))
    names = []
    if sid:
        names.extend([f"{sid}_thumb.jpg", f"{sid}_thumb.png", f"{sid}.jpg", f"{sid}.png"])
    dirs: list[Path] = []
    if tile.parent.parent.name.upper().startswith("BLOCKS"):
        dirs.append(tile.parent.parent.parent / "thumbs")
    dirs.append(tile.parent)
    for d in dirs:
        if not d.is_dir():
            continue
        for name in names:
            p = d / name
            if p.is_file():
                return p
    return None


def draw_overlay(tiles: pd.DataFrame, *, title: str, out_path: Path, tile_size: int = 224, max_canvas: int = 1600) -> Path:
    coords = []
    for _, row in tiles.iterrows():
        xy = parse_xy(row["path"])
        if xy:
            coords.append((xy[0], xy[1], str(row["path"])))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not coords:
        img = Image.new("RGB", (800, 400), (30, 30, 30))
        ImageDraw.Draw(img).text((20, 180), f"{title}\n(sem coordenadas no filename)", fill=(255, 80, 80))
        img.save(out_path)
        return out_path
    max_x = max(c[0] for c in coords) + tile_size
    max_y = max(c[1] for c in coords) + tile_size
    scale = min(1.0, max_canvas / max(max_x, max_y, 1))
    w, h = max(1, int(max_x * scale)), max(1, int(max_y * scale))
    sid = str(tiles["slide_id"].iloc[0]) if "slide_id" in tiles.columns else ""
    thumb = find_slide_thumb(sid, coords[0][2])
    if thumb and thumb.is_file():
        canvas = Image.open(thumb).convert("RGB").resize((w, h))
    else:
        canvas = Image.new("RGB", (w, h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    ts = max(2, int(tile_size * scale))
    for x, y, _ in coords:
        x0, y0 = int(x * scale), int(y * scale)
        draw.rectangle([x0, y0, x0 + ts, y0 + ts], outline=(220, 30, 30), width=3)
    canvas.save(out_path)
    return out_path


def overlays_for_regions(df: pd.DataFrame, region_col: str, marks: Sequence[str], out_dir: Path, max_slides: int = 12) -> list:
    arts = []
    key = "slide_id" if "slide_id" in df.columns else "patient_id"
    n = 0
    for mark in marks:
        sub = df.loc[df[region_col] == mark]
        for sid, g in sub.groupby(key):
            if n >= int(max_slides):
                break
            dest = out_dir / f"{mark}_{sid}.png"
            draw_overlay(g, title=f"{mark} {sid}", out_path=dest)
            arts.append(str(dest))
            n += 1
    return arts


def _disable_inplace_activations(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.ELU)) and getattr(m, "inplace", False):
            m.inplace = False


def _patch_densenet_forward_no_inplace(model: nn.Module) -> None:
    if getattr(model, "_gradcam_densenet_forward_patched", False):
        return
    if not hasattr(model, "features") or not hasattr(model, "classifier"):
        return

    def _forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        out = F.relu(features, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    model.forward = types.MethodType(_forward, model)
    model._gradcam_densenet_forward_patched = True


def compute_cam(model: nn.Module, model_key: str, x: torch.Tensor, target_class: int) -> np.ndarray:
    mk = normalize_model_key(model_key)
    _disable_inplace_activations(model)
    if mk == "densenet161":
        _patch_densenet_forward_no_inplace(model)
    target = gradcam_target_layer(model, mk)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd(_m, _i, o):
        activations.append(o.detach().clone())

    def _bwd(_m, _gi, go):
        gradients.append(go[0].detach().clone())

    h1 = target.register_forward_hook(_fwd)
    h2 = target.register_full_backward_hook(_bwd)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, int(target_class)]
        score.backward()
        if not activations or not gradients:
            raise RuntimeError("Grad-CAM: hooks nao capturaram ativacao/gradiente")
        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0))
        cam_np = cam.detach().cpu().numpy().astype(np.float32)
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, *, alpha: float = 0.45) -> np.ndarray:
    import matplotlib.pyplot as plt

    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    cam = np.asarray(cam, dtype=np.float32)
    if cam.shape[:2] != rgb.shape[:2]:
        cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8))
        cam_img = cam_img.resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
        cam = np.asarray(cam_img, dtype=np.float32) / 255.0
    cmap = plt.get_cmap("jet")
    heat = cmap(np.clip(cam, 0, 1))[..., :3].astype(np.float32)
    return np.clip((1.0 - float(alpha)) * rgb + float(alpha) * heat, 0, 1)


def _tile_rgb(path: str, size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _tensor_for(path: str, cfg: Cfg, device) -> torch.Tensor:
    tfm = build_transforms(cfg, is_training=False)
    t = tfm(Image.open(path).convert("RGB"))
    return t.unsqueeze(0).to(device)


# -----------------------------------------------------------------------------
# Item 8 — de que grupo do Venn os tiles do Grad-CAM saem
# -----------------------------------------------------------------------------
# Decisão de 6/set: B como figura principal, C como complemento.
#
# PRINCIPAL (`family_region`): as 4 regiões da partição ImageNet vs Phikon —
# `both`, `imagenet_only`, `phikon_only`, `neither`. Responde à pergunta da
# banca sobre consenso entre modelos numa figura legível e contável: o que o
# modelo de fundação vê que as CNNs não veem. As 16 regiões do Venn 2⁴ ficam
# como tabela de contagens, que a etapa já gera.
#
# COMPLEMENTO (`certainty_group`): `ge3`, `discord` e `none`. O `discord` já era
# calculado e descartado — é justamente a faixa onde as CNNs se dividem, a mais
# informativa das três, e incluí-la custa apenas mais 5 painéis.
# -----------------------------------------------------------------------------

CAM_FAMILY_REGIONS = ("both", "imagenet_only", "phikon_only", "neither")


def _cfg_groups(venn: Cfg, key: str, default: Sequence[str]) -> list[str]:
    """Lista explícita, inclusive vazia. Ausência da chave usa o padrão."""
    if key in venn and venn[key] is not None:
        return [str(x) for x in venn[key]]
    return [str(x) for x in default]


def sample_cam_tiles(
    fam: pd.DataFrame,
    *,
    groups: Sequence[str],
    per_class: int,
    n_classes: int,
    seed: int,
    group_col: str = "certainty_group",
) -> pd.DataFrame:
    """`per_class` tiles × classe PAM50 (y_true) × grupo de `group_col`, seed fixa."""
    if group_col not in fam.columns:
        raise KeyError(f"coluna de agrupamento ausente: {group_col!r}")
    parts = []
    for gi, g in enumerate(groups):
        subg = fam.loc[fam[group_col].astype(str) == str(g)]
        for y in range(int(n_classes)):
            sub = subg.loc[subg["y_true"].astype(int) == int(y)]
            if sub.empty:
                continue
            n = min(int(per_class), len(sub))
            picked = sub.sample(n=n, random_state=int(seed) + 1000 * gi + int(y)).copy()
            picked["cam_group"] = str(g)
            parts.append(picked)
    if not parts:
        return fam.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def run_tile_gradcam(
    cfg: Cfg,
    fam: pd.DataFrame,
    *,
    cnn_order: Sequence[str],
    out_dir: Path,
    groups: Sequence[str] | None = None,
    per_class: int | None = None,
    group_col: str = "family_region",
) -> list[str]:
    """Painel tile + 4 CNNs, amostrado por `group_col` × classe PAM50.

    Alvo da CAM = y_true. Na validação cruzada usa, para cada tile, o
    checkpoint do fold em que aquele paciente era teste — o único modelo das
    cinco que nunca viu o tile. Usar um checkpoint qualquer produziria mapas de
    atenção de um modelo que treinou naquele paciente.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    venn = cfg.get("family_venn") or {}
    if groups is None:
        key = "cam_family_regions" if group_col == "family_region" else "cam_certainty_groups"
        fallback = CAM_FAMILY_REGIONS if group_col == "family_region" else CERTAINTY_GROUPS
        groups = _cfg_groups(venn, key, list(venn.get("cam_groups") or fallback))
    groups = list(groups)
    per_class = int(per_class if per_class is not None else venn.get("cam_per_class") or 2)
    n_classes = int(cfg.get("num_classes") or 5)
    seed = int(cfg.get("seed") or 42)
    names = list(cfg.get("class_names") or [])
    shorts = short_class_names(names) if names else [str(i) for i in range(n_classes)]

    sample = sample_cam_tiles(
        fam, groups=groups, per_class=per_class, n_classes=n_classes, seed=seed, group_col=group_col
    )
    if sample.empty:
        print(f"[gradcam] nenhum tile nos grupos {groups} de {group_col} — pulando CAM.")
        return []

    device = get_device()
    size = int((cfg.get("data") or {}).get("image_size") or 224)
    out_dir.mkdir(parents=True, exist_ok=True)
    arts: list[str] = []
    # Agrupar por fold para carregar cada conjunto de checkpoints uma só vez.
    if "fold" in sample.columns:
        batches = [(int(f), g) for f, g in sample.groupby("fold", sort=True)]
    else:
        batches = [(None, sample)]

    for fold, rows in batches:
        pending: list[tuple[pd.Series, Path]] = []
        for _, row in rows.iterrows():
            y = int(row["y_true"])
            grp = str(row.get("cam_group") or row.get(group_col) or "")
            short = shorts[y] if 0 <= y < len(shorts) else str(y)
            dest = out_dir / f"cam_{grp}_{short}_{Path(str(row['path'])).stem[:40]}.png"
            if dest.is_file():
                arts.append(str(dest))
            else:
                pending.append((row, dest))
        if not pending:
            continue
        models = {}
        for mk in cnn_order:
            ckpt = _best_ckpt(mk, fold=fold, missing_ok=True)
            if ckpt is None:
                print(f"[gradcam] checkpoint ausente: {mk}" + (f" fold{fold}" if fold is not None else ""))
                continue
            models[mk] = load_trained_model(cfg, mk, ckpt, device)
            models[mk].eval()
        if not models:
            print("[gradcam] nenhum best.pt das CNNs — pulando CAM.")
            continue
        for row, dest in pending:
            path = str(row["path"])
            y = int(row["y_true"])
            grp = str(row.get("cam_group") or row.get(group_col) or "")
            nc = int(row.get("n_correct_bits") or 0)
            lab = str(row.get("label") or (names[y] if 0 <= y < len(names) else y))
            rgb = _tile_rgb(path, size)
            cams = {}
            x = _tensor_for(path, cfg, device)
            for mk, model in models.items():
                try:
                    cams[mk] = compute_cam(model, mk, x, y)
                except Exception as exc:
                    print(f"[gradcam] {mk} falhou ({exc})")
            keys = [m for m in cnn_order if m in cams]
            n = 1 + len(keys)
            fig, axes = plt.subplots(1, n, figsize=(max(3.0 * n, 6), 3.4))
            if n == 1:
                axes = [axes]
            axes[0].imshow(rgb)
            axes[0].set_title("tile", fontsize=8)
            axes[0].axis("off")
            for i, mk in enumerate(keys):
                axes[i + 1].imshow(overlay_cam(rgb, cams[mk]))
                axes[i + 1].set_title(mk, fontsize=7)
                axes[i + 1].axis("off")
            extra = f"  fold {fold}" if fold is not None else ""
            fig.suptitle(f"{lab}  [{group_col}={grp}]  n_correct={nc}{extra}", fontsize=9)
            fig.tight_layout()
            fig.savefig(dest, dpi=120, bbox_inches="tight")
            plt.close(fig)
            arts.append(str(dest))
        del models
        if device.type == "cuda":
            import torch as _t

            _t.cuda.empty_cache()
    return arts


def _attach_slide_id(df: pd.DataFrame) -> pd.DataFrame:
    if "slide_id" in df.columns:
        return df
    out = df.copy()
    out["slide_id"] = out["path"].map(lambda p: Path(str(p)).parent.name)
    return out


def _stat_token(path: Path) -> str:
    if not path.is_file():
        return f"{path.name}:missing"
    st = path.stat()
    return f"{path.name}:{st.st_mtime_ns}:{st.st_size}"


def _best_ckpt(
    model_key: str, *, fold: Optional[int] = None, missing_ok: bool = False
) -> Path | None:
    root = project_root() / "results" / "checkpoints"
    mk = "phikon" if str(model_key).lower().startswith("phikon") else normalize_model_key(model_key)
    subs = [f"fold{int(fold)}"] if fold is not None else [""]
    candidates = [root / mk / s / "best.pt" for s in subs]
    if mk == "phikon":
        candidates += [root / "phikon_probe" / s / "best.pt" for s in subs]
    for p in candidates:
        if p.is_file():
            return p
    if missing_ok:
        return None
    raise FileNotFoundError(
        f"best.pt ausente para {mk}{subs[0] and '/' + subs[0]}. Rode o notebook 04, 05 ou 051."
    )


def _pred_path(model_key: str, *, protocol: str = PROTOCOL_CV) -> Path:
    """CSV de predições de tile do modelo, conforme o protocolo em vigor."""
    root = project_root() / "results" / "checkpoints"
    mk = "phikon" if str(model_key).lower().startswith("phikon") else str(model_key)
    fname = OOF_PRED_NAME if protocol == PROTOCOL_CV else "predicoes_tile_test.csv"
    p = root / mk / fname
    if p.is_file():
        return p
    if mk == "phikon":
        legacy = root / "phikon_probe" / fname
        if legacy.is_file():
            return legacy
    return p


def explain_metrics_tag(cfg: Cfg, cnn_order: Sequence[str]) -> str:
    """Fingerprint de preds + best.pt + knobs do family_venn (padrão QC)."""
    venn = cfg.get("family_venn") or {}
    protocol = split_protocol(cfg)
    keys = list(cnn_order) + ["phikon"]
    files = []
    for mk in keys:
        ckpt = _best_ckpt(mk, missing_ok=True)
        files.append(_stat_token(ckpt) if ckpt is not None else f"{mk}:best:missing")
        files.append(_stat_token(_pred_path(mk, protocol=protocol)))
    payload = {
        "v": 2,
        "protocol": protocol,
        "files": files,
        "certainty_min_correct": int(venn.get("certainty_min_correct") or 3),
        "cam_family_regions": _cfg_groups(venn, "cam_family_regions", CAM_FAMILY_REGIONS),
        "cam_certainty_groups": _cfg_groups(venn, "cam_certainty_groups", CERTAINTY_GROUPS),
        "cam_per_class": int(venn.get("cam_per_class") or 2),
        "extract_features": bool(venn.get("extract_features", True)),
        "mark": list(venn.get("mark") or ["phikon_only", "imagenet_only"]),
        "max_overlay_slides": int(venn.get("max_overlay_slides") or 12),
        "seed": int(cfg.get("seed") or 42),
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _reuse_finished(cfg: Cfg, *, venn_dir: Path, cert_dir: Path, tag: str) -> Optional[Cfg]:
    summ = venn_dir / "explain_summary.json"
    needed = [
        summ,
        venn_dir / "membership_test.csv",
        venn_dir / "REGION_COUNTS_16.csv",
        venn_dir / "PARTICAO_FAMILIA.csv",
        venn_dir / "CERTAINTY_COUNTS.csv",
        venn_dir / "JACCARD_ACERTOS.csv",
        venn_dir / "KAPPA_COHEN.csv",
        venn_dir / "venn4_cnns.png",
        venn_dir / "upset_regioes.png",
        venn_dir / "venn2_familia.png",
        venn_dir / "concordancia_jaccard_kappa.png",
    ]
    extract = bool((cfg.get("family_venn") or {}).get("extract_features", True))
    if extract:
        needed.extend(
            [
                cert_dir / "HOMOGENEIDADE_COSSENO.csv",
                cert_dir / "pca_certeza.png",
                cert_dir / "index.csv",
            ]
        )
    if not all(p.is_file() for p in needed):
        return None
    if extract and not any(cert_dir.glob("embeddings_*.npy")):
        return None
    try:
        prev = json.loads(summ.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not prev.get("ok"):
        return None
    if prev.get("metrics_tag") != tag:
        return None
    for p in list(prev.get("overlays") or []) + list(prev.get("gradcam") or []):
        if p and not Path(p).is_file():
            return None
    prev.setdefault("status", "reused")
    prev["reused"] = True
    print("[07] reusando resultados já gravados em results/relatorios/")
    with progress(total=1, desc="07 — Venn (cache)") as pbar:
        _print_explain_report(prev, pd.read_csv(venn_dir / "PARTICAO_FAMILIA.csv"), pd.read_csv(venn_dir / "CERTAINTY_COUNTS.csv"))
        pbar.update(1)
    return prev


def _cnn_head(model: nn.Module, model_key: str) -> nn.Module:
    mk = normalize_model_key(model_key)
    if mk == "resnet50":
        return model.fc
    return model.classifier


def _head_relu(head: nn.Module) -> nn.Module:
    for m in head.modules():
        if isinstance(m, (nn.ReLU, nn.ReLU6)):
            return m
    raise RuntimeError("cabeça sem ReLU — esperado Linear → ReLU → Dropout → Linear")


def _l2_unit(z: torch.Tensor) -> torch.Tensor:
    """L2 em fp32. AMP/SiLU do EfficientNet pode estourar; NaN/Inf viram zero."""
    z = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0)
    z = F.normalize(z, dim=1, eps=1e-6)
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _finite_emb(z: np.ndarray) -> np.ndarray:
    z = np.nan_to_num(np.asarray(z, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if z.ndim == 1:
        z = z.reshape(1, -1)
    if z.size == 0:
        return z
    nrm = np.linalg.norm(z, axis=1, keepdims=True)
    np.maximum(nrm, 1e-6, out=nrm)
    return (z / nrm).astype(np.float32)


def _emb_ok(z: np.ndarray, n: int) -> bool:
    return z.ndim == 2 and int(z.shape[0]) == int(n) and z.size > 0 and bool(np.isfinite(z).all())


def _batch_for_infer(cfg: Cfg, mk: str) -> int:
    if is_frozen_probe(mk):
        section = "uni" if normalize_model_key(mk) == "uni" else "phikon"
        return int((cfg.get(section) or {}).get("batch_size") or 8)
    micro = (cfg.get("cnn") or {}).get("batch_size_by_model") or {}
    return int(micro.get(mk, 8))


@torch.no_grad()
def _extract_cnn_hidden(model: nn.Module, model_key: str, xb: torch.Tensor) -> torch.Tensor:
    captured: list[torch.Tensor] = []
    relu = _head_relu(_cnn_head(model, model_key))
    h = relu.register_forward_hook(lambda _m, _i, o: captured.append(o.detach()))
    try:
        model(xb)
    finally:
        h.remove()
    if not captured:
        raise RuntimeError(f"hook ReLU vazio ({model_key})")
    z = captured[0]
    if z.ndim > 2:
        z = torch.flatten(z, 1)
    return _l2_unit(z)


def _membership_loader(fam: pd.DataFrame, cfg: Cfg, batch_size: int):
    work = fam.copy()
    work["label_idx"] = work["y_true"].astype(int)
    return make_loader(work, cfg, is_training=False, batch_size=int(batch_size), shuffle=False)


def extract_model_embeddings(
    cfg: Cfg,
    fam: pd.DataFrame,
    model_key: str,
    *,
    device,
) -> np.ndarray:
    """Embeddings dos tiles, na ordem de `fam`.

    Na validação cruzada extrai fold a fold, com o checkpoint do fold em que
    cada paciente era teste. Um único checkpoint daria features de um modelo
    que treinou em 4/5 da coorte, e a análise de similaridade intra-classe que
    consome isto ficaria otimista.
    """
    mk = "phikon" if str(model_key).lower().startswith("phikon") else normalize_model_key(model_key)
    if "fold" in fam.columns and fam["fold"].notna().any():
        folds = sorted({int(f) for f in fam["fold"].dropna().unique()})
        if all(_best_ckpt(mk, fold=f, missing_ok=True) is not None for f in folds):
            pos = np.arange(len(fam))
            chunks: list[tuple[np.ndarray, np.ndarray]] = []
            for f in folds:
                sel = pos[fam["fold"].to_numpy() == f]
                z = _extract_embeddings_one(cfg, fam.iloc[sel], mk, device=device, fold=f)
                chunks.append((sel, z))
            dims = {int(z.shape[1]) for _, z in chunks if z.size}
            if len(dims) > 1:
                raise ValueError(f"{mk}: folds devolveram dimensões diferentes: {sorted(dims)}")
            dim = dims.pop() if dims else 1
            out = np.zeros((len(fam), dim), dtype=np.float32)
            for sel, z in chunks:
                if z.size:
                    out[sel] = z
            return _finite_emb(out)
    return _finite_emb(_extract_embeddings_one(cfg, fam, mk, device=device, fold=None))


def _extract_embeddings_one(
    cfg: Cfg,
    fam: pd.DataFrame,
    mk: str,
    *,
    device,
    fold: Optional[int] = None,
) -> np.ndarray:
    ckpt = _best_ckpt(mk, fold=fold)
    bs = _batch_for_infer(cfg, mk)
    loader = _membership_loader(fam, cfg, bs)
    chunks: list[np.ndarray] = []
    # fp32: EfficientNet+SiLU em AMP explode Inf → NaN no L2 e o PCA quebra.
    if is_frozen_probe(mk):
        model = load_probe(cfg, ckpt, device, section=normalize_model_key(mk))
        model.eval()
        for xb, _y, _path, _pat in progress(loader, desc=f"07 — feat {mk}", leave=False):
            xb = xb.to(device, non_blocking=True)
            z = _l2_unit(model.encode_cls(xb))
            chunks.append(z.cpu().numpy().astype(np.float32))
        del model
    else:
        model = load_trained_model(cfg, mk, ckpt, device)
        model.eval()
        for xb, _y, _path, _pat in progress(loader, desc=f"07 — feat {mk}", leave=False):
            xb = xb.to(device, non_blocking=True)
            z = _extract_cnn_hidden(model, mk, xb)
            chunks.append(z.cpu().numpy().astype(np.float32))
        del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not chunks:
        return np.zeros((0, 1), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def mean_pairwise_cosine(z: np.ndarray) -> float:
    z = _finite_emb(z)
    n = int(z.shape[0])
    if n < 2:
        return float("nan")
    sim = z @ z.T
    iu = np.triu_indices(n, k=1)
    return float(sim[iu].mean())


def homogeneity_table(
    embs: dict[str, np.ndarray],
    index: pd.DataFrame,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Cosseno médio intra (label × certainty_group), com delta vs none/discord."""
    labels = list(class_names) + ["ALL"]
    rows = []
    for mk, z in embs.items():
        if len(z) != len(index):
            raise AssertionError(f"embeddings {mk}: {len(z)} ≠ index {len(index)}")
        for lab in labels:
            if lab == "ALL":
                lab_mask = np.ones(len(index), dtype=bool)
            else:
                lab_mask = index["label"].astype(str).to_numpy() == str(lab)
            stats: dict[str, tuple[float, int]] = {}
            for g in CERTAINTY_GROUPS:
                m = lab_mask & (index["certainty_group"].astype(str).to_numpy() == g)
                stats[g] = (mean_pairwise_cosine(z[m]), int(m.sum()))
            none_c = stats["none"][0]
            disc_c = stats["discord"][0]
            for g in CERTAINTY_GROUPS:
                mean_g, n_g = stats[g]
                rows.append(
                    {
                        "model": mk,
                        "label": lab,
                        "certainty_group": g,
                        "n": n_g,
                        "mean_cosine_intra": None if mean_g != mean_g else round(float(mean_g), 6),
                        "delta_vs_none": None
                        if mean_g != mean_g or none_c != none_c
                        else round(float(mean_g - none_c), 6),
                        "delta_vs_discord": None
                        if mean_g != mean_g or disc_c != disc_c
                        else round(float(mean_g - disc_c), 6),
                    }
                )
    return pd.DataFrame(rows)


def _reduce_2d(z: np.ndarray, seed: int = 42) -> tuple[np.ndarray, str]:
    z = _finite_emb(z)
    n = int(z.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), "PCA"
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32), "PCA"
    if n >= 5:
        try:
            import umap

            xy = umap.UMAP(n_components=2, random_state=int(seed)).fit_transform(z)
            return np.asarray(xy, dtype=np.float32), "UMAP"
        except Exception:
            pass
    from sklearn.decomposition import PCA

    n_comp = min(2, z.shape[1], n - 1 if n > 1 else 1)
    n_comp = max(1, n_comp)
    xy = PCA(n_components=n_comp, random_state=int(seed)).fit_transform(z)
    if xy.shape[1] == 1:
        xy = np.concatenate([xy, np.zeros((n, 1), dtype=xy.dtype)], axis=1)
    return np.asarray(xy, dtype=np.float32), "PCA"


def plot_certeza_2d(
    embs: dict[str, np.ndarray],
    index: pd.DataFrame,
    class_names: Sequence[str],
    out_path: Path,
    *,
    seed: int = 42,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in list(CNN_ORDER) + ["phikon"] if k in embs]
    if not keys:
        keys = list(embs.keys())
    n = max(1, len(keys))
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.8 * nrows))
    axes_l = np.atleast_1d(axes).ravel()
    shorts = short_class_names(class_names) if class_names else []
    palette = plt.get_cmap("tab10")
    markers = {"ge3": "o", "discord": "^", "none": "x"}
    for ax, mk in zip(axes_l, keys):
        xy, method = _reduce_2d(embs[mk], seed=seed)
        for yi, name in enumerate(class_names):
            color = palette(yi % 10)
            short = shorts[yi] if yi < len(shorts) else str(name)
            for g, marker in markers.items():
                m = (index["y_true"].astype(int).to_numpy() == int(yi)) & (
                    index["certainty_group"].astype(str).to_numpy() == g
                )
                if not m.any():
                    continue
                ax.scatter(
                    xy[m, 0],
                    xy[m, 1],
                    c=[color],
                    marker=marker,
                    s=14,
                    alpha=0.75,
                    linewidths=0.4,
                    label=f"{short}/{g}" if ax is axes_l[0] else None,
                )
        ax.set_title(f"{mk} ({method})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes_l[len(keys) :]:
        ax.axis("off")
    handles, labels = axes_l[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(6, len(handles)), fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
    else:
        fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_feature_extraction(
    cfg: Cfg,
    fam: pd.DataFrame,
    *,
    cnn_order: Sequence[str],
    cert_dir: Path,
) -> dict[str, Any]:
    """Uma passada no teste: 512 após ReLU (CNNs) e CLS 768 (Phikon). L2-norm + cache."""
    apply_torch_runtime(cfg)
    device = get_device()
    names = list(cfg.get("class_names") or [])
    cert_dir.mkdir(parents=True, exist_ok=True)
    index = fam[
        [
            c
            for c in (
                "path",
                "patient_id",
                "slide_id",
                "y_true",
                "label",
                "mask",
                "n_correct_bits",
                "certainty_group",
                "consensus",
                "family_region",
            )
            if c in fam.columns
        ]
    ].copy()
    index_path = cert_dir / "index.csv"
    index.to_csv(index_path, index=False, encoding="utf-8-sig")

    keys = list(cnn_order) + ["phikon"]
    embs: dict[str, np.ndarray] = {}
    npy_paths = []
    for mk in keys:
        dest = cert_dir / f"embeddings_{mk}.npy"
        z: np.ndarray | None = None
        if dest.is_file():
            try:
                cached = np.load(dest)
            except Exception:
                cached = None
            if cached is not None and _emb_ok(cached, len(index)):
                z = np.asarray(cached, dtype=np.float32)
                print(f"[07] reusando {dest.name}")
            elif cached is not None:
                print(f"[07] {dest.name} com NaN/Inf — reextraindo em fp32")
        if z is None:
            z = extract_model_embeddings(cfg, fam, mk, device=device)
            if len(z) != len(index):
                raise AssertionError(f"{mk}: {len(z)} embeddings ≠ {len(index)} tiles")
            z = _finite_emb(z)
            np.save(dest, z)
        embs[mk] = z
        npy_paths.append(str(dest))

    homo = homogeneity_table(embs, index, names)
    homo_path = cert_dir / "HOMOGENEIDADE_COSSENO.csv"
    homo.to_csv(homo_path, index=False, encoding="utf-8-sig")
    pca_path = plot_certeza_2d(
        embs, index, names, cert_dir / "pca_certeza.png", seed=int(cfg.get("seed") or 42)
    )
    return {
        "index_path": str(index_path),
        "embedding_paths": npy_paths,
        "homogeneity_path": str(homo_path),
        "pca_path": str(pca_path),
        "n_embeddings": int(len(index)),
    }


def _print_explain_report(out: dict, summary: pd.DataFrame, cert: pd.DataFrame | None = None) -> None:
    print("=" * 64)
    print("07 - VENN 2^4 + CERTEZA + GRAD-CAM (tile)")
    print("=" * 64)
    print(summary.to_string(index=False))
    if cert is not None and not cert.empty:
        print("-" * 64)
        print(cert.to_string(index=False))
    if out.get("venn4_path"):
        print("\nConsenso (figuras para o escrito)")
        print("-" * 64)
        for label, key in (
            ("Venn 4 CNNs   ", "venn4_path"),
            ("UpSet regioes ", "upset_path"),
            ("Venn familia  ", "venn2_family_path"),
            ("Jaccard/kappa ", "agreement_path"),
        ):
            if out.get(key):
                print(f"  {label}: {out[key]}")
    print(f"overlays: {len(out.get('overlays') or [])}  gradcam: {len(out.get('gradcam') or [])}")
    if out.get("gradcam_family"):
        print(
            f"  CAM principal (regiao de familia {out.get('cam_family_regions')}): "
            f"{len(out['gradcam_family'])} paineis em {out.get('gradcam_family_dir')}"
        )
    if out.get("gradcam_certainty"):
        print(
            f"  CAM complemento (grupo de certeza {out.get('cam_certainty_groups')}): "
            f"{len(out['gradcam_certainty'])} paineis em {out.get('gradcam_certainty_dir')}"
        )
    if out.get("homogeneity_path"):
        print(f"features: {out['homogeneity_path']}")
    print("=" * 64)


def run_explain(cfg: Cfg, *, force: bool = False) -> Cfg:
    """16 regiões, certeza 3–4 redes, overlay na thumb, CAM por PAM50, embeddings.

    Saída: results/relatorios/venn/, gradcam/ e certeza/. slide_cam proibido.
    """
    venn = cfg.get("family_venn") or {}
    if bool(venn.get("slide_cam")):
        raise ValueError("Contrato: family_venn.slide_cam deve ser false.")
    protocol = split_protocol(cfg)
    preds = pred_csv_map(protocol=protocol)
    cnn_order = [m for m in ((cfg.get("cnn") or {}).get("model_order") or CNN_ORDER) if m in preds]
    if len(cnn_order) < 4:
        raise FileNotFoundError(
            f"07 precisa das 4 CNNs. Achei {cnn_order}. Rode o notebook 04"
            + (" (e consolide o OOF dos 5 folds)." if protocol == PROTOCOL_CV else ".")
        )
    if "phikon" not in preds:
        raise FileNotFoundError("07 família precisa do probe. Rode o notebook 05.")

    results = project_root() / "results"
    venn_dir = results / "relatorios" / "venn"
    overlay_dir = results / "relatorios" / "overlays"
    cam_dir = results / "relatorios" / "gradcam"
    cert_dir = results / "relatorios" / "certeza"
    venn_dir.mkdir(parents=True, exist_ok=True)
    tag = explain_metrics_tag(cfg, cnn_order)
    if not force:
        reused = _reuse_finished(cfg, venn_dir=venn_dir, cert_dir=cert_dir, tag=tag)
        if reused is not None:
            return reused

    names = list(cfg.get("class_names") or [])
    min_correct = int(venn.get("certainty_min_correct") or 3)
    extract = bool(venn.get("extract_features", True))
    n_steps = 5 if extract else 4

    etapa = progress(total=n_steps, desc="07 — Venn, certeza e Grad-CAM")
    try:
        tables = {m: pd.read_csv(preds[m]) for m in cnn_order}
        aligned = align_ok_tables(tables, cnn_order)
        etapa.update(1)

        ph = pd.read_csv(preds["phikon"])
        fam = family_quotient(attach_phikon(aligned, ph), cnn_order=cnn_order)
        fam = attach_certainty(fam, cnn_order, min_correct=min_correct, class_names=names)
        fam = _attach_slide_id(fam)
        counts = region_counts(fam, cnn_order)
        counts.to_csv(venn_dir / "REGION_COUNTS_16.csv", index=False, encoding="utf-8-sig")
        summary = family_summary(fam)
        summary.to_csv(venn_dir / "PARTICAO_FAMILIA.csv", index=False, encoding="utf-8-sig")
        (results / "relatorios" / "PARTICAO_FAMILIA.csv").write_text(
            (venn_dir / "PARTICAO_FAMILIA.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )
        cert = certainty_counts(fam, names)
        cert.to_csv(venn_dir / "CERTAINTY_COUNTS.csv", index=False, encoding="utf-8-sig")
        (results / "relatorios" / "CERTAINTY_COUNTS.csv").write_text(
            (venn_dir / "CERTAINTY_COUNTS.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )
        fam.to_csv(venn_dir / "membership_test.csv", index=False, encoding="utf-8-sig")

        # Consenso pedido pela banca: Venn, UpSet, Jaccard e kappa.
        jac, kap = agreement_matrices(fam, cnn_order)
        jac.to_csv(venn_dir / "JACCARD_ACERTOS.csv", encoding="utf-8-sig")
        kap.to_csv(venn_dir / "KAPPA_COHEN.csv", encoding="utf-8-sig")
        venn_figs = {
            "venn4_path": str(save_venn4_figure(counts, cnn_order, venn_dir / "venn4_cnns.png")),
            "upset_path": str(save_upset_figure(counts, cnn_order, venn_dir / "upset_regioes.png")),
            "venn2_family_path": str(save_family_venn2_figure(summary, venn_dir / "venn2_familia.png")),
            "agreement_path": str(
                save_agreement_heatmaps(jac, kap, venn_dir / "concordancia_jaccard_kappa.png")
            ),
            "jaccard_path": str(venn_dir / "JACCARD_ACERTOS.csv"),
            "kappa_path": str(venn_dir / "KAPPA_COHEN.csv"),
        }
        etapa.update(1)

        marks = list(venn.get("mark") or ["phikon_only", "imagenet_only"])
        max_slides = int(venn.get("max_overlay_slides") or 12)
        overlays = overlays_for_regions(fam, "family_region", marks, overlay_dir, max_slides=max_slides)
        overlays += overlays_for_regions(fam, "certainty_group", ["ge3"], overlay_dir, max_slides=max_slides)
        etapa.update(1)

        apply_torch_runtime(cfg)
        # Item 8: principal por região de família, complemento por grupo de certeza.
        fam_regions = _cfg_groups(venn, "cam_family_regions", CAM_FAMILY_REGIONS)
        cert_groups = _cfg_groups(venn, "cam_certainty_groups", CERTAINTY_GROUPS)
        cams_family = (
            run_tile_gradcam(
                cfg,
                fam,
                cnn_order=cnn_order,
                out_dir=cam_dir / "familia",
                groups=fam_regions,
                group_col="family_region",
            )
            if fam_regions
            else []
        )
        cams_cert = (
            run_tile_gradcam(
                cfg,
                fam,
                cnn_order=cnn_order,
                out_dir=cam_dir / "certeza",
                groups=cert_groups,
                group_col="certainty_group",
            )
            if cert_groups
            else []
        )
        cams = cams_family + cams_cert
        etapa.update(1)

        feat: dict[str, Any] = {}
        if extract:
            feat = run_feature_extraction(cfg, fam, cnn_order=cnn_order, cert_dir=cert_dir)
            etapa.update(1)
    finally:
        etapa.close()

    out = {
        "ok": True,
        "status": "ok",
        "stage": "07",
        "n_tiles": int(len(fam)),
        "metrics_tag": tag,
        "reused": False,
        "counts_path": str(venn_dir / "REGION_COUNTS_16.csv"),
        "family_path": str(venn_dir / "PARTICAO_FAMILIA.csv"),
        "certainty_path": str(venn_dir / "CERTAINTY_COUNTS.csv"),
        "membership_path": str(venn_dir / "membership_test.csv"),
        **venn_figs,
        "jaccard_preview": jac.round(4).to_dict(),
        "kappa_preview": kap.round(4).to_dict(),
        "overlays": overlays,
        "gradcam": cams,
        "gradcam_family": cams_family,
        "gradcam_certainty": cams_cert,
        "gradcam_family_dir": str(cam_dir / "familia"),
        "gradcam_certainty_dir": str(cam_dir / "certeza"),
        "cam_family_regions": fam_regions,
        "cam_certainty_groups": cert_groups,
        "family_preview": summary.to_dict(orient="records"),
        "regions_preview": counts.to_dict(orient="records"),
        "certainty_preview": cert.to_dict(orient="records"),
        "homogeneity_path": feat.get("homogeneity_path"),
        "pca_path": feat.get("pca_path"),
        "index_path": feat.get("index_path"),
        "embedding_paths": feat.get("embedding_paths") or [],
    }
    _print_explain_report(out, summary, cert)
    (venn_dir / "explain_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out
