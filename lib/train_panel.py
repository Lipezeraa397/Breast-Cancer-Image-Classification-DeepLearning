"""Painel de treino no estilo TCC1: curvas, matrizes e CSVs para a escrita.

O checkpoint continua a ser escolhido por `val_f1_patient`. Este módulo só
exporta o que já foi medido (accuracy, balanced acc, F1 tile/paciente).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from lib.metrics import accuracy, balanced_accuracy, confusion, macro_f1, per_class_f1

Cfg = dict[str, Any]

HISTORY_KEYS = (
    "epoch",
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "train_f1",
    "val_f1",
    "val_balanced_acc",
    "val_f1_patient",
    "val_patient_acc",
    "val_patient_balanced_acc",
    "lr",
)

FIG_CURVES_TV = "01_curvas_treino_validacao.png"
FIG_CURVES_VAL = "02_curvas_apenas_validacao.png"
FIG_CM_TILE = "03_matriz_confusao_teste_tile.png"
FIG_F1_BAR = "04_f1_por_classe_teste.png"
FIG_CM_PAT = "05_matriz_confusao_teste_paciente.png"


def short_class_name(name: str) -> str:
    s = str(name)
    return s.split(".", 1)[1] if s.startswith("BRCA.") else s


def history_frame(history: dict) -> pd.DataFrame:
    """Alinha séries de comprimentos diferentes (resume de histórico antigo)."""
    n = max((len(history.get(k) or []) for k in HISTORY_KEYS), default=0)
    cols = {}
    for k in HISTORY_KEYS:
        seq = list(history.get(k) or [])
        if k == "epoch" and not seq:
            seq = list(range(1, n + 1))
        if len(seq) < n:
            seq = seq + [None] * (n - len(seq))
        cols[k] = seq[:n]
    return pd.DataFrame(cols)


def _try_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _mark_best(ax, best_epoch: Optional[int]) -> None:
    if best_epoch is None:
        return
    ax.axvline(int(best_epoch), color="gray", ls="--", lw=1, alpha=0.85)


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_train_val_curves(
    history: dict,
    out_path: Path,
    title: str,
    *,
    best_epoch: Optional[int] = None,
    dpi: int = 120,
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None:
        return None
    df = history_frame(history)
    if df.empty:
        return None
    ep = df["epoch"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    if df["train_loss"].notna().any():
        axes[0].plot(ep, df["train_loss"], label="Treino")
    if df["val_loss"].notna().any():
        axes[0].plot(ep, df["val_loss"], label="Validação")
    _style(axes[0], "Época", "Loss (cross-entropy)", "Perda")
    axes[0].legend(fontsize=8)

    if df["train_acc"].notna().any():
        axes[1].plot(ep, df["train_acc"], label="Treino")
    if df["val_acc"].notna().any():
        axes[1].plot(ep, df["val_acc"], label="Validação")
    axes[1].set_ylim(0, 1.02)
    _style(axes[1], "Época", "Acurácia (0–1)", "Acurácia")
    axes[1].legend(fontsize=8)

    if df["train_f1"].notna().any():
        axes[2].plot(ep, df["train_f1"], label="Treino")
    if df["val_f1"].notna().any():
        axes[2].plot(ep, df["val_f1"], label="Validação")
    axes[2].set_ylim(0, 1.02)
    _style(axes[2], "Época", "F1-macro (0–1)", "F1-macro tile")
    axes[2].legend(fontsize=8)

    for ax in axes:
        _mark_best(ax, best_epoch)
    fig.suptitle(title, y=1.02, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_curves(
    history: dict,
    out_path: Path,
    title: str,
    *,
    best_epoch: Optional[int] = None,
    dpi: int = 120,
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None:
        return None
    df = history_frame(history)
    if df.empty:
        return None
    ep = df["epoch"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    if df["val_acc"].notna().any():
        axes[0].plot(ep, df["val_acc"], color="tab:green", marker="o", ms=3, label="acc tile")
    if df["val_balanced_acc"].notna().any():
        axes[0].plot(ep, df["val_balanced_acc"], color="tab:olive", marker="s", ms=3, label="balanced acc")
    if df["val_patient_acc"].notna().any():
        axes[0].plot(ep, df["val_patient_acc"], color="tab:cyan", ls="--", marker=".", ms=4, label="acc paciente")
    axes[0].set_ylim(0, 1.02)
    _style(axes[0], "Época", "Acurácia (0–1)", "Acurácia de validação")
    axes[0].legend(fontsize=8)

    if df["val_f1"].notna().any():
        axes[1].plot(ep, df["val_f1"], color="tab:purple", marker="o", ms=3, label="F1 tile")
    if df["val_f1_patient"].notna().any():
        axes[1].plot(ep, df["val_f1_patient"], color="#3b6d9a", ls="--", marker="s", ms=3, label="F1 paciente")
    axes[1].set_ylim(0, 1.02)
    _style(axes[1], "Época", "F1-macro (0–1)", "F1 de validação (checkpoint = paciente)")
    axes[1].legend(fontsize=8)

    if df["val_loss"].notna().any():
        axes[2].plot(ep, df["val_loss"], color="tab:red", marker="o", ms=3)
    _style(axes[2], "Época", "Loss", "Loss de validação")

    for ax in axes:
        _mark_best(ax, best_epoch)
    fig.suptitle(title, y=1.02, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: Path,
    title: str,
    *,
    dpi: int = 120,
    cbar_label: str = "Contagem",
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None:
        return None
    cm = np.asarray(cm, dtype=np.int64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )
    labels = [short_class_name(c) for c in class_names]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    im0 = axes[0].imshow(cm, cmap="Blues")
    im1 = axes[1].imshow(cm_norm, cmap="YlGn", vmin=0, vmax=1)
    for ax, mat, fmt, im, ttl in (
        (axes[0], cm, "d", im0, "Contagens"),
        (axes[1], cm_norm, ".2f", im1, "Normalizada (recall por linha)"),
    ):
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(ttl)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = f"{int(val)}" if fmt == "d" else f"{val:.2f}"
                color = "white" if (fmt == "d" and val > mat.max() / 2) or (fmt != "d" and val > 0.55) else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, y=1.02, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_f1_bars(
    tile_f1: dict[str, float],
    patient_f1: dict[str, float],
    out_path: Path,
    title: str,
    *,
    dpi: int = 120,
) -> Optional[Path]:
    plt = _try_pyplot()
    if plt is None:
        return None
    names = list(tile_f1.keys())
    labels = [short_class_name(n) for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - w / 2, [tile_f1[n] for n in names], w, label="tile", color="steelblue")
    ax.bar(x + w / 2, [patient_f1.get(n, 0.0) for n in names], w, label="paciente", color="#3b6d9a")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    _style(ax, "Classe", "F1 (0–1)", title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_overlay_compact(
    history: dict,
    out_path: Path,
    title: str,
    *,
    best_epoch: Optional[int] = None,
    dpi: int = 120,
) -> Optional[Path]:
    """`curvas.png` legado (laudo / notebook antigo): loss + F1 + acc."""
    plt = _try_pyplot()
    if plt is None:
        return None
    df = history_frame(history)
    if df.empty:
        return None
    ep = df["epoch"].tolist()
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    if df["train_loss"].notna().any():
        ax.plot(ep, df["train_loss"], label="train loss", color="#888")
    ax2 = ax.twinx()
    if df["val_f1"].notna().any():
        ax2.plot(ep, df["val_f1"], label="val F1 tile", color="#b33")
    if df["val_f1_patient"].notna().any():
        ax2.plot(ep, df["val_f1_patient"], label="val F1 paciente", color="#3b6d9a", ls="--")
    if df["val_acc"].notna().any():
        ax2.plot(ep, df["val_acc"], label="val acc tile", color="tab:green", ls=":")
    ax.set_xlabel("época")
    ax.set_ylabel("loss")
    ax2.set_ylabel("F1 / acc")
    ax.set_title(title)
    _mark_best(ax, best_epoch)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _write_cm_csv(cm: np.ndarray, class_names: Sequence[str], path: Path) -> Path:
    names = [str(c) for c in class_names]
    idx = [f"real_{short_class_name(c)}" for c in names]
    cols = [f"pred_{short_class_name(c)}" for c in names]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=idx, columns=cols).to_csv(path, encoding="utf-8-sig")
    return path


def _report_txt(y_true, y_pred, class_names: Sequence[str], path: Path, header: str) -> Path:
    labels = list(range(len(class_names)))
    text = classification_report(
        np.asarray(y_true, dtype=int),
        np.asarray(y_pred, dtype=int),
        labels=labels,
        target_names=[str(c) for c in class_names],
        digits=4,
        zero_division=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{header}\n\n{text}", encoding="utf-8")
    return path


def export_train_panel(
    *,
    out_dir: Path,
    history: dict,
    model_key: str,
    class_names: Sequence[str],
    best_epoch: int,
    checkpoint_metric: str,
    test_tile: Optional[dict[str, Any]] = None,
    test_patient: Optional[dict[str, Any]] = None,
    run_meta: Optional[dict[str, Any]] = None,
    n_classes: int = 5,
) -> dict[str, Any]:
    """Grava CSV + PNG do painel. Não escolhe checkpoint."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = [str(x) for x in class_names] or [str(i) for i in range(n_classes)]
    title = f"{model_key} — checkpoint={checkpoint_metric} @ época {int(best_epoch)}"
    paths: dict[str, str] = {}

    hist_csv = out_dir / "training_history.csv"
    history_frame(history).to_csv(hist_csv, index=False, encoding="utf-8-sig")
    paths["training_history"] = str(hist_csv)

    p = plot_train_val_curves(history, fig_dir / FIG_CURVES_TV, title, best_epoch=best_epoch)
    if p:
        paths["fig_curves_tv"] = str(p)
    p = plot_val_curves(history, fig_dir / FIG_CURVES_VAL, title, best_epoch=best_epoch)
    if p:
        paths["fig_curves_val"] = str(p)
    p = plot_overlay_compact(history, out_dir / "curvas.png", f"{model_key} — treino", best_epoch=best_epoch)
    if p:
        paths["fig_overlay"] = str(p)

    summary_row: dict[str, Any] = {
        "modelo": model_key,
        "checkpoint_metric": checkpoint_metric,
        "best_epoch": int(best_epoch),
    }

    if test_tile is not None and len(np.asarray(test_tile.get("y_true", []))) > 0:
        yt, yp = test_tile["y_true"], test_tile["y_pred"]
        cm = confusion(yt, yp, n_classes)
        tile_f1 = per_class_f1(yt, yp, names)
        summary_row.update(
            {
                "n_test_tile": int(len(yt)),
                "test_acc_tile": float(test_tile.get("acc") if test_tile.get("acc") is not None else accuracy(yt, yp)),
                "test_f1_tile": float(test_tile.get("f1") if test_tile.get("f1") is not None else macro_f1(yt, yp, n_classes)),
                "test_balanced_acc_tile": float(
                    test_tile.get("balanced_acc")
                    if test_tile.get("balanced_acc") is not None
                    else balanced_accuracy(yt, yp, n_classes)
                ),
            }
        )
        _write_cm_csv(cm, names, out_dir / "confusion_tile_counts.csv")
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums != 0,
        )
        pd.DataFrame(
            cm_norm,
            index=[f"real_{short_class_name(c)}" for c in names],
            columns=[f"pred_{short_class_name(c)}" for c in names],
        ).to_csv(out_dir / "confusion_tile_normalized.csv", encoding="utf-8-sig")
        paths["confusion_tile"] = str(out_dir / "confusion_tile_counts.csv")
        _report_txt(yt, yp, names, out_dir / "classification_report_tile.txt", f"Modelo: {model_key} | teste tile")
        p = plot_confusion(cm, names, fig_dir / FIG_CM_TILE, f"{model_key} — teste tile")
        if p:
            paths["fig_cm_tile"] = str(p)
    else:
        tile_f1 = {n: 0.0 for n in names}

    if test_patient is not None and len(np.asarray(test_patient.get("y_true", []))) > 0:
        yt, yp = test_patient["y_true"], test_patient["y_pred"]
        cm = confusion(yt, yp, n_classes)
        pat_f1 = per_class_f1(yt, yp, names)
        summary_row.update(
            {
                "n_test_patient": int(len(yt)),
                "test_acc_patient": float(accuracy(yt, yp)),
                "test_f1_patient": float(macro_f1(yt, yp, n_classes)),
                "test_balanced_acc_patient": float(balanced_accuracy(yt, yp, n_classes)),
            }
        )
        _write_cm_csv(cm, names, out_dir / "confusion_paciente_counts.csv")
        pd.DataFrame({"patient_id": test_patient.get("patients") or [], "y_true": yt, "y_pred": yp}).to_csv(
            out_dir / "predicoes_paciente_test.csv", index=False, encoding="utf-8-sig"
        )
        _report_txt(yt, yp, names, out_dir / "classification_report_paciente.txt", f"Modelo: {model_key} | teste paciente")
        p = plot_confusion(cm, names, fig_dir / FIG_CM_PAT, f"{model_key} — teste paciente (voto mole)")
        if p:
            paths["fig_cm_patient"] = str(p)
        paths["pred_patient"] = str(out_dir / "predicoes_paciente_test.csv")
    else:
        pat_f1 = {n: 0.0 for n in names}

    if tile_f1:
        rows = []
        for n in names:
            rows.append({"classe": n, "f1_tile": tile_f1.get(n, 0.0), "f1_paciente": pat_f1.get(n, 0.0)})
        mc = pd.DataFrame(rows)
        mc.to_csv(out_dir / "metrics_per_class.csv", index=False, encoding="utf-8-sig")
        paths["metrics_per_class"] = str(out_dir / "metrics_per_class.csv")
        p = plot_f1_bars(tile_f1, pat_f1, fig_dir / FIG_F1_BAR, f"{model_key} — F1 por classe (teste)")
        if p:
            paths["fig_f1_bar"] = str(p)

    pd.DataFrame([summary_row]).to_csv(out_dir / "metrics_test_resumo.csv", index=False, encoding="utf-8-sig")
    paths["metrics_test"] = str(out_dir / "metrics_test_resumo.csv")

    meta = dict(run_meta or {})
    meta.update(
        {
            "model_key": model_key,
            "checkpoint_metric": checkpoint_metric,
            "best_epoch": int(best_epoch),
            "class_names": names,
            "panel_files": paths,
        }
    )
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    paths["run_config"] = str(out_dir / "run_config.json")

    fig_list = [paths[k] for k in ("fig_curves_tv", "fig_curves_val", "fig_cm_tile", "fig_f1_bar", "fig_cm_patient") if k in paths]
    return {"paths": paths, "figs": fig_list, "summary": summary_row, "fig_dir": str(fig_dir)}


def collect_panel_figs(stage_out: dict) -> list[tuple[str, str]]:
    """Lista (título, png) a partir do JSON da etapa 04/05, para o notebook."""
    items: list[tuple[str, str]] = []
    models = stage_out.get("models")
    if isinstance(models, dict):
        for mk, row in models.items():
            folds = row.get("folds") if isinstance(row, dict) else None
            if isinstance(folds, dict):
                for fi, r in sorted(folds.items(), key=lambda kv: int(kv[0])):
                    for p in (r or {}).get("panel_figs") or []:
                        if p and Path(p).is_file():
                            items.append((f"{mk} · fold {fi} · {Path(p).stem}", str(p)))
            else:
                for p in (row or {}).get("panel_figs") or []:
                    if p and Path(p).is_file():
                        items.append((f"{mk} · {Path(p).stem}", str(p)))
    top_folds = stage_out.get("folds")
    if isinstance(top_folds, dict):
        mk = str(stage_out.get("model_key") or "phikon")
        for fi, r in sorted(top_folds.items(), key=lambda kv: int(kv[0])):
            for p in (r or {}).get("panel_figs") or []:
                if p and Path(p).is_file():
                    items.append((f"{mk} · fold {fi} · {Path(p).stem}", str(p)))
    for p in stage_out.get("panel_figs") or []:
        if p and Path(p).is_file():
            items.append((Path(p).stem, str(p)))
    if stage_out.get("curve_path") and Path(stage_out["curve_path"]).is_file():
        items.append(("curvas", str(stage_out["curve_path"])))
    seen = set()
    uniq = []
    for t, p in items:
        if p not in seen:
            seen.add(p)
            uniq.append((t, p))
    return uniq
