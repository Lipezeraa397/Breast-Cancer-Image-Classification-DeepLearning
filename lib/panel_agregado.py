"""Etapa 11 — curvas e matrizes agregadas dos 5 folds (sem retreino).

Lê `training_history.csv` e `predicoes_tile_oof.csv` já gravados pela etapa 04.
Treino e validação viram a média ± desvio entre folds. O teste não tem série
por época: a barra é a métrica no OOF (coorte inteira) e a haste é o desvio
entre os folds. A matriz de confusão também é a do OOF, não a de um fold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from lib.aggregate import soft_vote
from lib.common import project_root
from lib.engine import OOF_PRED_NAME
from lib.metrics import accuracy, balanced_accuracy, confusion, macro_f1
from lib.train_panel import plot_confusion, short_class_name

Cfg = dict[str, Any]

MODEL_LABELS = {
    "resnet50": "ResNet50",
    "efficientnet_b3": "EfficientNet-B3",
    "densenet161": "DenseNet161",
    "vgg19": "VGG19",
    "phikon": "Phikon",
}
MODEL_COLORS = {
    "resnet50": "#4e79a7",
    "efficientnet_b3": "#f28e2b",
    "densenet161": "#59a14f",
    "vgg19": "#b07aa1",
    "phikon": "#e15759",
}
# Entram na matriz OOF. Ficam fora das curvas: só a sonda linear é treinada.
PROBE_MODELS = ("phikon",)

TRAIN_PANELS = (
    ("train_loss", "Loss (cross-entropy)", "Perda", None),
    ("train_acc", "Acurácia (0–1)", "Acurácia", (0.0, 1.02)),
    ("train_f1", "F1-macro (0–1)", "F1-macro tile", (0.0, 1.02)),
)
VAL_PANELS = (
    ("val_loss", "Loss (cross-entropy)", "Perda", None),
    ("val_acc", "Acurácia (0–1)", "Acurácia", (0.0, 1.02)),
    ("val_f1", "F1-macro (0–1)", "F1-macro", (0.0, 1.02)),
)
# No painel de validação, a série de paciente usa a mesma cor e linha tracejada.
VAL_PATIENT = {
    "val_acc": "val_patient_acc",
    "val_f1": "val_f1_patient",
}

TEST_BARS = (
    ("f1_tile", "test_f1_tile", "F1 tile"),
    ("acc_tile", "test_acc_tile", "Acurácia tile"),
    ("f1_patient", "test_f1_patient", "F1 paciente"),
    ("acc_patient", "test_acc_patient", "Acurácia paciente"),
)


def _label(model_key: str) -> str:
    return MODEL_LABELS.get(model_key, model_key)


def _color(model_key: str) -> str:
    return MODEL_COLORS.get(model_key, "#555555")


def _try_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _fold_dirs(model_dir: Path) -> list[Path]:
    dirs = [p for p in model_dir.glob("fold*") if p.is_dir() and (p / "training_history.csv").is_file()]
    return sorted(dirs, key=lambda p: int(p.name.replace("fold", "") or 0))


def _mean_std(frames: list[pd.DataFrame], columns: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cat = pd.concat(frames, ignore_index=True)
    present = [c for c in columns if c in cat.columns]
    grouped = cat.groupby("epoch", sort=True)[present]
    mean = grouped.mean()
    std = grouped.std(ddof=1) if cat["fold"].nunique() > 1 else mean * 0.0
    return mean, std.fillna(0.0)


def _load_histories(model_dir: Path) -> list[pd.DataFrame]:
    frames = []
    for fold_dir in _fold_dirs(model_dir):
        df = pd.read_csv(fold_dir / "training_history.csv")
        if df.empty or "epoch" not in df.columns:
            continue
        df = df.copy()
        df["epoch"] = df["epoch"].astype(int)
        df["fold"] = fold_dir.name
        frames.append(df)
    return frames


def _fold_test_table(model_dir: Path) -> pd.DataFrame:
    rows = []
    for fold_dir in _fold_dirs(model_dir):
        path = fold_dir / "metrics_test_resumo.csv"
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        row["fold"] = fold_dir.name
        rows.append(row)
    return pd.DataFrame(rows)


def _oof_bundle(df: pd.DataFrame, n_classes: int) -> dict[str, Any]:
    yt = df["y_true"].to_numpy(dtype=int)
    yp = df["y_pred"].to_numpy(dtype=int)
    agg = soft_vote(df, n_classes)
    ytp = agg["y_true"].to_numpy(dtype=int)
    ypp = agg["y_pred_soft"].to_numpy(dtype=int)
    return {
        "f1_tile": macro_f1(yt, yp, n_classes),
        "acc_tile": accuracy(yt, yp),
        "balanced_acc_tile": balanced_accuracy(yt, yp, n_classes),
        "f1_patient": macro_f1(ytp, ypp, n_classes),
        "acc_patient": accuracy(ytp, ypp),
        "balanced_acc_patient": balanced_accuracy(ytp, ypp, n_classes),
        "n_tiles": int(len(df)),
        "n_patients": int(len(agg)),
        "n_folds": int(df["fold"].nunique()) if "fold" in df.columns else 1,
        "y_true_tile": yt,
        "y_pred_tile": yp,
        "y_true_patient": ytp,
        "y_pred_patient": ypp,
    }


def _plot_split_curves(
    by_model: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    panels: Sequence[tuple[str, str, str, Optional[tuple[float, float]]]],
    out_path: Path,
    title: str,
    *,
    patient_of: Optional[dict[str, str]] = None,
    note: str = "",
    dpi: int = 140,
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None or not by_model:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5.1 * len(panels), 4.3))
    if len(panels) == 1:
        axes = [axes]
    handles = []
    labels = []
    seen: set[str] = set()
    for ax, (key, ylabel, panel_title, ylim) in zip(axes, panels):
        for mk, (mean, std) in by_model.items():
            if key not in mean.columns:
                continue
            ep = mean.index.to_numpy()
            y = mean[key].to_numpy(dtype=float)
            s = std[key].to_numpy(dtype=float) if key in std.columns else np.zeros_like(y)
            color = _color(mk)
            (line,) = ax.plot(ep, y, color=color, lw=1.8)
            ax.fill_between(ep, y - s, y + s, color=color, alpha=0.16, linewidth=0)
            if mk not in seen:
                handles.append(line)
                labels.append(_label(mk))
                seen.add(mk)
            twin = (patient_of or {}).get(key)
            if twin and twin in mean.columns:
                yp = mean[twin].to_numpy(dtype=float)
                sp = std[twin].to_numpy(dtype=float) if twin in std.columns else np.zeros_like(yp)
                ax.plot(ep, yp, color=color, lw=1.4, ls="--")
                ax.fill_between(ep, yp - sp, yp + sp, color=color, alpha=0.08, linewidth=0)
        ax.set_xlabel("Época")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title + ("" if not note or key not in (patient_of or {}) else "\n" + note))
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=12, y=1.16)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_test_bars(
    summary: pd.DataFrame,
    model_order: Sequence[str],
    out_path: Path,
    *,
    dpi: int = 140,
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None or summary.empty:
        return None
    keys = [k for k, _, _ in TEST_BARS]
    labels = [lab for _, _, lab in TEST_BARS]
    if any(k not in summary.columns for k in keys):
        return None
    present = [
        mk
        for mk in model_order
        if mk in set(summary["modelo"]) and summary.loc[summary["modelo"] == mk, keys].notna().all(axis=None)
    ]
    if not present:
        return None
    x = np.arange(len(labels))
    w = 0.8 / max(1, len(present))
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for i, mk in enumerate(present):
        row = summary.loc[summary["modelo"] == mk].iloc[0]
        vals = [float(row[k]) for k in keys]
        err = [float(row[f"{k}_fold_sd"]) if pd.notna(row.get(f"{k}_fold_sd")) else 0.0 for k in keys]
        offset = (i - (len(present) - 1) / 2) * w
        ax.bar(
            x + offset,
            vals,
            w * 0.92,
            yerr=err,
            capsize=3,
            label=_label(mk),
            color=_color(mk),
            error_kw={"elinewidth": 1, "ecolor": "#333333"},
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Métrica no teste (0–1)")
    ax.set_title("Teste OOF — barra = coorte inteira; haste = desvio entre folds")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_panel_agregado(cfg: Cfg, *, model_order: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Agrega os folds das CNNs e grava as figuras em `results/figuras/11_agregado/`."""
    curve_order = list(model_order or (cfg.get("cnn") or {}).get("model_order") or [
        mk for mk in MODEL_LABELS if mk not in PROBE_MODELS
    ])
    order = list(curve_order)
    for extra in PROBE_MODELS:
        if extra not in order:
            order.append(extra)
    curve_set = set(curve_order)
    names = [str(x) for x in (cfg.get("class_names") or [])]
    n_classes = len(names) or 5
    if not names:
        names = [str(i) for i in range(n_classes)]
    ckpt_root = project_root() / "results" / "checkpoints"
    out_dir = project_root() / "results" / "figuras" / "11_agregado"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_stats: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    val_stats: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    curve_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    figs: list[tuple[str, str]] = []
    train_cols = [p[0] for p in TRAIN_PANELS]
    val_cols = [p[0] for p in VAL_PANELS] + list(VAL_PATIENT.values())

    for mk in order:
        model_dir = ckpt_root / mk
        frames = _load_histories(model_dir) if mk in curve_set else []
        if mk in curve_set and not frames:
            print(f"[{mk}] sem training_history.csv — curvas omitidas.")
            continue
        if frames:
            mean_tr, std_tr = _mean_std(frames, train_cols)
            mean_va, std_va = _mean_std(frames, val_cols)
            train_stats[mk] = (mean_tr, std_tr)
            val_stats[mk] = (mean_va, std_va)
            block = mean_tr.copy()
            block.columns = [f"mean_{c}" for c in block.columns]
            for c in std_tr.columns:
                block[f"std_{c}"] = std_tr[c]
            for c in mean_va.columns:
                block[f"mean_{c}"] = mean_va[c]
                block[f"std_{c}"] = std_va[c]
            block = block.reset_index()
            block.insert(0, "modelo", mk)
            block.insert(1, "n_folds", len(frames))
            curve_rows.append(block)

        oof_path = model_dir / OOF_PRED_NAME
        fold_test = _fold_test_table(model_dir)
        row: dict[str, Any] = {"modelo": mk, "rotulo": _label(mk), "n_folds_curva": len(frames)}
        if oof_path.is_file():
            pred = pd.read_csv(oof_path)
            bundle = _oof_bundle(pred, n_classes)
            for key, fold_col, _lab in TEST_BARS:
                row[key] = float(bundle[key])
                if fold_col in fold_test.columns and len(fold_test) > 1:
                    row[f"{key}_fold_sd"] = float(fold_test[fold_col].std(ddof=1))
                else:
                    row[f"{key}_fold_sd"] = np.nan
            row["balanced_acc_tile"] = float(bundle["balanced_acc_tile"])
            row["balanced_acc_patient"] = float(bundle["balanced_acc_patient"])
            row["n_tiles"] = bundle["n_tiles"]
            row["n_patients"] = bundle["n_patients"]
            row["n_folds_oof"] = bundle["n_folds"]
            cm_tile = confusion(bundle["y_true_tile"], bundle["y_pred_tile"], n_classes)
            cm_pat = confusion(bundle["y_true_patient"], bundle["y_pred_patient"], n_classes)
            _write_cm(cm_tile, names, out_dir / f"confusion_tile_oof_{mk}.csv")
            _write_cm(cm_pat, names, out_dir / f"confusion_paciente_oof_{mk}.csv")
            p_tile = plot_confusion(
                cm_tile,
                names,
                out_dir / f"matriz_tile_oof_{mk}.png",
                f"{_label(mk)} — teste tile, OOF (todos os folds)",
            )
            p_pat = plot_confusion(
                cm_pat,
                names,
                out_dir / f"matriz_paciente_oof_{mk}.png",
                f"{_label(mk)} — teste paciente (voto mole), OOF (todos os folds)",
            )
            if p_tile:
                figs.append((f"{_label(mk)} · matriz de confusão geral (tile)", str(p_tile)))
            if p_pat:
                figs.append((f"{_label(mk)} · matriz de confusão geral (paciente)", str(p_pat)))
        else:
            print(f"[{mk}] sem {OOF_PRED_NAME} — teste e matriz omitidos.")
        summary_rows.append(row)

    figs_front: list[tuple[str, str]] = []
    p = _plot_split_curves(
        train_stats,
        TRAIN_PANELS,
        out_dir / "01_curvas_treino.png",
        "Treino — média ± desvio entre os 5 folds",
    )
    if p:
        figs_front.append(("Treino (média dos folds)", str(p)))
    p = _plot_split_curves(
        val_stats,
        VAL_PANELS,
        out_dir / "02_curvas_validacao.png",
        "Validação — média ± desvio entre os 5 folds",
        patient_of=VAL_PATIENT,
        note="cheio = tile, tracejado = paciente",
    )
    if p:
        figs_front.append(("Validação (média dos folds)", str(p)))

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary.to_csv(out_dir / "teste_oof_resumo.csv", index=False, encoding="utf-8-sig")
    p = _plot_test_bars(summary, curve_order, out_dir / "03_teste_oof.png")
    if p:
        figs_front.append(("Teste OOF (coorte inteira)", str(p)))

    if curve_rows:
        pd.concat(curve_rows, ignore_index=True).to_csv(
            out_dir / "curvas_media_folds.csv", index=False, encoding="utf-8-sig"
        )

    ordered = figs_front + figs
    print(f"11 - CURVAS E MATRIZES AGREGADAS")
    print(f"Pasta: {out_dir}")
    for title, path in ordered:
        print(f"  {title}: {Path(path).name}")
    return {"ok": True, "dir": str(out_dir), "figs": ordered, "resumo": summary}


def _write_cm(cm: np.ndarray, class_names: Sequence[str], path: Path) -> Path:
    labels = [short_class_name(c) for c in class_names]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=[f"real_{c}" for c in labels], columns=[f"pred_{c}" for c in labels]).to_csv(
        path, encoding="utf-8-sig"
    )
    return path
