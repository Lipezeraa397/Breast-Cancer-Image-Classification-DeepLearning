"""Etapa 15 — teste dos folds com a época de maior F1 no treino.

O `best.pt` oficial foi escolhido por `val_f1_patient` (média móvel) e, no fim
do treino, substituído pelo soup das melhores épocas de validação. Esta etapa
não retreina e não altera `results/checkpoints/`. Para cada fold lê
`history.json`, escolhe a época de maior `train_f1` com a mesma janela e o
mesmo mínimo de época da config, carrega `epochs/epoch_XXX.pt` e roda o teste
daquele fold.

As predições ficam em `results/eval_treino_best/<modelo>/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch

from lib.common import progress, project_root
from lib.datasets import load_universe, make_loader, subset_split
from lib.engine import (
    _smooth_scores,
    channels_last_enabled,
    consolidate_oof_predictions,
    eval_loader,
    get_device,
    patient_metrics_from_eval,
    save_pred_csv,
)
from lib.models import MODEL_KEYS, build_model, normalize_model_key
from lib.split import apply_fold, load_folds, n_folds_available
from lib.train_probe import _build_probe, assert_frozen, get_probe_spec

Cfg = dict[str, Any]

CNN_KEYS = set(MODEL_KEYS)
DEFAULT_MODELS = ("resnet50", "efficientnet_b3", "densenet161", "vgg19", "phikon")
SCORE_KEY = "train_f1"


def eval_root() -> Path:
    return project_root() / "results" / "eval_treino_best"


def _section_name(model_key: str) -> str:
    return "cnn" if model_key in CNN_KEYS else model_key


def _section(cfg: Cfg, model_key: str) -> dict[str, Any]:
    return dict(cfg.get(_section_name(model_key)) or {})


def _batch_size(cfg: Cfg, model_key: str) -> int:
    sec = _section(cfg, model_key)
    if model_key in CNN_KEYS:
        micro = sec.get("batch_size_by_model") or {}
        return int(micro.get(model_key, 8))
    return int(sec.get("batch_size") or 8)


def _read_history(fold_dir: Path) -> dict[str, Any]:
    path = fold_dir / "history.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    last = fold_dir / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"histórico ausente em {fold_dir}")
    blob = torch.load(last, map_location="cpu", weights_only=False)
    history = blob.get("history") if isinstance(blob, dict) else None
    if not isinstance(history, dict) or not history.get(SCORE_KEY):
        raise FileNotFoundError(f"{fold_dir} sem {SCORE_KEY} no histórico")
    return history


def _history_sig(history: dict[str, Any]) -> str:
    raw = json.dumps(history.get(SCORE_KEY) or [], separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def best_train_epoch(history: dict[str, Any], window: int, min_epoch: int) -> dict[str, Any]:
    """Época de maior F1-macro de tile no treino.

    Usa a média móvel de `checkpoint_smooth_window`, ignorando épocas anteriores
    a `checkpoint_min_epoch`, no mesmo critério do checkpoint de validação.
    Empate fica com a época mais tardia.
    """
    epochs = [int(v) for v in (history.get("epoch") or [])]
    raw_scores = [float(v) for v in (history.get(SCORE_KEY) or [])]
    if not epochs or len(epochs) != len(raw_scores):
        raise ValueError(f"histórico sem {SCORE_KEY} alinhado às épocas")
    raw_map = {ep: sc for ep, sc in zip(epochs, raw_scores)}
    smoothed = _smooth_scores(history, int(window), int(min_epoch), SCORE_KEY)
    if smoothed:
        epoch, score = max(smoothed, key=lambda item: (item[1], item[0]))
        return {
            "epoch": int(epoch),
            "train_f1": float(raw_map[int(epoch)]),
            "train_f1_smooth": float(score),
            "smoothed": True,
        }
    eligible = [(ep, sc) for ep, sc in raw_map.items() if ep >= int(min_epoch)] or list(raw_map.items())
    epoch, score = max(eligible, key=lambda item: (item[1], item[0]))
    return {
        "epoch": int(epoch),
        "train_f1": float(score),
        "train_f1_smooth": None,
        "smoothed": False,
    }


def _official_val(fold_dir: Path) -> dict[str, Any]:
    path = fold_dir / "train_summary.json"
    if not path.is_file():
        return {}
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {
        "val_best_epoch": blob.get("best_epoch"),
        "val_best_f1": blob.get("best_val_f1"),
        "val_soup_epochs": blob.get("soup_epochs"),
        "val_test_f1_tile": blob.get("test_f1_tile"),
        "val_test_f1_patient": blob.get("test_f1_patient"),
        "val_test_acc_patient": blob.get("test_acc_patient"),
    }


def _resolve_models(models: Optional[list[str]]) -> list[str]:
    asked = list(models) if models else list(DEFAULT_MODELS)
    return [normalize_model_key(name) for name in asked]


def _fold_ids(cfg: Cfg, only_folds: Optional[list[int]]) -> tuple[pd.DataFrame, list[int]]:
    folds_tab = load_folds(cfg)
    total = n_folds_available(folds_tab)
    ids = [int(f) for f in (only_folds if only_folds is not None else range(total))]
    known = set(folds_tab["fold"].astype(int))
    bad = [f for f in ids if f not in known]
    if bad:
        raise ValueError(f"folds inexistentes em folds.csv: {bad}")
    return folds_tab, ids


def plan_train_best(
    cfg: Cfg,
    models: Optional[list[str]] = None,
    *,
    only_folds: Optional[list[int]] = None,
) -> pd.DataFrame:
    """Lista, sem inferência, a época de treino que cada fold vai testar."""
    keys = _resolve_models(models)
    _, fold_ids = _fold_ids(cfg, only_folds)
    rows = []
    for model_key in keys:
        sec = _section(cfg, model_key)
        window = int(sec.get("checkpoint_smooth_window") or 3)
        min_epoch = int(sec.get("checkpoint_min_epoch") or 3)
        for fi in fold_ids:
            fold_dir = project_root() / "results" / "checkpoints" / model_key / f"fold{fi}"
            history = _read_history(fold_dir)
            choice = best_train_epoch(history, window, min_epoch)
            ckpt = fold_dir / "epochs" / f"epoch_{choice['epoch']:03d}.pt"
            row = {
                "model": model_key,
                "fold": int(fi),
                "epoch": int(choice["epoch"]),
                "train_f1": choice["train_f1"],
                "train_f1_smooth": choice["train_f1_smooth"],
                "smooth_window": window,
                "min_epoch": min_epoch,
                "ckpt": str(ckpt),
                "ckpt_ok": ckpt.is_file(),
            }
            row.update(_official_val(fold_dir))
            rows.append(row)
    return pd.DataFrame(rows)


def _selection_path(model_key: str, fold: int) -> Path:
    return eval_root() / model_key / f"fold{fold}" / "selecao.json"


def _reuse_row(model_key: str, fold: int, sig: str, epoch: int, force: bool) -> Optional[dict[str, Any]]:
    if force:
        return None
    path = _selection_path(model_key, fold)
    pred = path.parent / "predicoes_tile_test.csv"
    if not path.is_file() or not pred.is_file():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if int(blob.get("epoch") or -1) != int(epoch) or blob.get("history_sig") != sig:
        return None
    if blob.get("score_key") != SCORE_KEY:
        return None
    blob["reused"] = True
    return blob


def _build_eval_model(cfg: Cfg, model_key: str, device: torch.device) -> torch.nn.Module:
    if model_key in CNN_KEYS:
        cnn = cfg.get("cnn") or {}
        model = build_model(
            model_key,
            int(cfg.get("num_classes") or 5),
            dropout=float(cnn.get("dropout") or 0.4),
            head_hidden=int(cnn.get("head_hidden") or 512),
            pretrained=False,
        )
    else:
        spec = get_probe_spec(model_key)
        model = _build_probe(cfg, spec, tiny=False)
    model = model.to(device)
    model.eval()
    return model


def _load_epoch(
    model: torch.nn.Module,
    ckpt: Path,
    device: torch.device,
    model_key: str,
    *,
    channels_last: bool,
) -> None:
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    if model_key not in CNN_KEYS:
        assert_frozen(model)
    model.load_state_dict(state, strict=True)
    if channels_last and model_key in CNN_KEYS:
        model.to(memory_format=torch.channels_last)
    model.eval()
    if model_key not in CNN_KEYS:
        assert_frozen(model)


def _metrics_from_eval(pred: dict[str, Any], n_classes: int, cfg: Cfg) -> dict[str, Any]:
    patients = patient_metrics_from_eval(pred, n_classes, cfg)
    return {
        "test_f1_tile": float(pred["f1"]),
        "test_acc_tile": float(pred["acc"]),
        "test_f1_patient": float(patients["f1"]),
        "test_acc_patient": float(patients["acc"]),
        "test_balanced_acc_patient": float(patients["balanced_acc"]),
        "n_test_tiles": int(len(pred["y_true"])),
        "n_test_patients": int(patients["n"]),
    }


def _row_from_saved(blob: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "model",
        "fold",
        "epoch",
        "train_f1",
        "train_f1_smooth",
        "test_f1_tile",
        "test_acc_tile",
        "test_f1_patient",
        "test_acc_patient",
        "test_balanced_acc_patient",
        "n_test_tiles",
        "n_test_patients",
        "val_best_epoch",
        "val_best_f1",
        "val_soup_epochs",
        "val_test_f1_tile",
        "val_test_f1_patient",
        "val_test_acc_patient",
        "reused",
        "ckpt",
    )
    return {key: blob.get(key) for key in keep}


def run_eval_train_best(
    cfg: Cfg,
    models: Optional[list[str]] = None,
    *,
    only_folds: Optional[list[int]] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Inferência do teste de cada fold com a época de maior `train_f1`."""
    keys = _resolve_models(models)
    folds_tab, fold_ids = _fold_ids(cfg, only_folds)
    total_folds = n_folds_available(folds_tab)
    df = load_universe(cfg)
    device = get_device()
    n_classes = int(cfg.get("num_classes") or 5)
    use_cl = channels_last_enabled(cfg, "cnn") and device.type == "cuda"
    rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []

    etapa = progress(total=len(keys) * len(fold_ids), desc="15 — teste pelo treino")
    try:
        for model_key in keys:
            sec = _section(cfg, model_key)
            window = int(sec.get("checkpoint_smooth_window") or 3)
            min_epoch = int(sec.get("checkpoint_min_epoch") or 3)
            bs = _batch_size(cfg, model_key)
            pending: list[tuple[int, dict[str, Any], str, Path]] = []
            for fi in fold_ids:
                src = project_root() / "results" / "checkpoints" / model_key / f"fold{fi}"
                history = _read_history(src)
                choice = best_train_epoch(history, window, min_epoch)
                sig = _history_sig(history)
                cached = _reuse_row(model_key, fi, sig, int(choice["epoch"]), force)
                if cached is not None:
                    print(
                        f"[{model_key} fold{fi}] reusando época {choice['epoch']} "
                        f"(train_f1={choice['train_f1']:.4f})"
                    )
                    rows.append(_row_from_saved(cached))
                    etapa.update(1)
                    continue
                ckpt = src / "epochs" / f"epoch_{int(choice['epoch']):03d}.pt"
                if not ckpt.is_file():
                    raise FileNotFoundError(
                        f"{model_key} fold{fi}: época {choice['epoch']} escolhida pelo treino, "
                        f"arquivo ausente: {ckpt}"
                    )
                pending.append((fi, choice, sig, ckpt))

            model = None
            if pending:
                print(f"[{model_key}] carregando arquitetura para {len(pending)} fold(s)")
                model = _build_eval_model(cfg, model_key, device)
            for fi, choice, sig, ckpt in pending:
                src = project_root() / "results" / "checkpoints" / model_key / f"fold{fi}"
                dest = eval_root() / model_key / f"fold{fi}"
                dest.mkdir(parents=True, exist_ok=True)
                print(
                    f"[{model_key} fold{fi}] teste com época {choice['epoch']} "
                    f"train_f1={choice['train_f1']:.4f} smooth={choice['train_f1_smooth']}"
                )
                _load_epoch(model, ckpt, device, model_key, channels_last=use_cl)
                fold_df = apply_fold(df, folds_tab, fi)
                test_df = subset_split(fold_df, "test")
                if test_df.empty:
                    raise RuntimeError(f"{model_key} fold{fi}: split de teste vazio")
                loader = make_loader(test_df, cfg, is_training=False, batch_size=bs, shuffle=False)
                pred = eval_loader(
                    model,
                    loader,
                    device,
                    n_classes=n_classes,
                    desc=f"{model_key} fold{fi} teste ep {choice['epoch']}",
                    channels_last=use_cl and model_key in CNN_KEYS,
                )
                csv_path = save_pred_csv(pred, dest / "predicoes_tile_test.csv", n_classes)
                metrics = _metrics_from_eval(pred, n_classes, cfg)
                blob = {
                    "model": model_key,
                    "fold": int(fi),
                    "score_key": SCORE_KEY,
                    "epoch": int(choice["epoch"]),
                    "train_f1": choice["train_f1"],
                    "train_f1_smooth": choice["train_f1_smooth"],
                    "smoothed": bool(choice["smoothed"]),
                    "smooth_window": window,
                    "min_epoch": min_epoch,
                    "history_sig": sig,
                    "ckpt": str(ckpt),
                    "pred_csv": str(csv_path),
                    "reused": False,
                }
                blob.update(metrics)
                blob.update(_official_val(src))
                (dest / "selecao.json").write_text(
                    json.dumps(blob, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
                rows.append(_row_from_saved(blob))
                print(
                    f"[{model_key} fold{fi}] teste  "
                    f"F1-tile={metrics['test_f1_tile']:.4f}  "
                    f"F1-paciente={metrics['test_f1_patient']:.4f}  "
                    f"acc-paciente={metrics['test_acc_patient']:.4f}"
                )
                etapa.update(1)
                del pred, loader
            if model is not None:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            present = [
                fi
                for fi in range(total_folds)
                if (eval_root() / model_key / f"fold{fi}" / "predicoes_tile_test.csv").is_file()
            ]
            if len(present) == total_folds:
                oof = consolidate_oof_predictions(eval_root() / model_key, present)
                oof_csv = Path(oof["oof_path"])
                frame = pd.read_csv(oof_csv)
                prob_cols = [f"y_prob_{c}" for c in range(n_classes)]
                missing_prob = [c for c in prob_cols if c not in frame.columns]
                if missing_prob:
                    raise KeyError(f"{oof_csv} sem colunas {missing_prob}")
                patients = patient_metrics_from_eval(
                    {
                        "paths": frame["path"].astype(str).tolist(),
                        "patients": frame["patient_id"].astype(str).tolist(),
                        "y_true": frame["y_true"].to_numpy(),
                        "y_pred": frame["y_pred"].to_numpy(),
                        "y_prob": frame[prob_cols].to_numpy(dtype="float32"),
                    },
                    n_classes,
                    cfg,
                )
                oof_rows.append(
                    {
                        "model": model_key,
                        "n_patients": int(patients["n"]),
                        "n_tiles": int(oof["oof_n_tiles"]),
                        "f1_tile": float(oof["oof_f1_tile"]),
                        "acc_tile": float(oof["oof_acc_tile"]),
                        "f1_patient": float(patients["f1"]),
                        "acc_patient": float(patients["acc"]),
                        "oof_path": str(oof_csv),
                    }
                )
                print(
                    f"[{model_key}] OOF  {patients['n']} pacientes  "
                    f"F1-tile={oof['oof_f1_tile']:.4f}  F1-paciente={patients['f1']:.4f}"
                )
            else:
                missing = [fi for fi in range(total_folds) if fi not in present]
                print(f"[{model_key}] OOF pendente — faltam os folds {missing}")
    finally:
        etapa.close()

    root = eval_root()
    root.mkdir(parents=True, exist_ok=True)
    fold_df = _merge_table(root / "resumo_folds.csv", pd.DataFrame(rows), ["model", "fold"])
    oof_df = _merge_table(root / "resumo_oof.csv", pd.DataFrame(oof_rows), ["model"])
    if len(fold_df):
        fold_df.to_csv(root / "resumo_folds.csv", index=False, encoding="utf-8-sig")
    if len(oof_df):
        oof_df.to_csv(root / "resumo_oof.csv", index=False, encoding="utf-8-sig")
    _print_report(fold_df, oof_df)
    return {
        "ok": True,
        "status": "ok",
        "device": str(device),
        "models": keys,
        "folds": fold_ids,
        "fold_table": fold_df,
        "oof_table": oof_df,
        "resumo_folds": str(root / "resumo_folds.csv"),
        "resumo_oof": str(root / "resumo_oof.csv"),
    }


def _merge_table(path: Path, fresh: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Uma sessão com poucos modelos não apaga as linhas já gravadas dos outros."""
    if fresh.empty:
        if path.is_file():
            return pd.read_csv(path)
        return fresh
    if not path.is_file():
        return fresh
    old = pd.read_csv(path)
    if any(col not in old.columns for col in keys):
        return fresh
    for frame in (old, fresh):
        if "fold" in frame.columns and "fold" in keys:
            frame["fold"] = pd.to_numeric(frame["fold"], errors="coerce").astype("Int64")
    mask = old.set_index(keys).index.isin(fresh.set_index(keys).index)
    kept = old.loc[~mask]
    return pd.concat([kept, fresh], ignore_index=True)


def _print_report(fold_df: pd.DataFrame, oof_df: pd.DataFrame) -> None:
    print("=" * 72)
    print("15 - TESTE PELA MELHOR ÉPOCA DE TREINO")
    print("=" * 72)
    if fold_df.empty:
        print("nenhum fold avaliado")
        print("=" * 72)
        return
    show = [
        "model",
        "fold",
        "epoch",
        "train_f1",
        "test_f1_patient",
        "val_best_epoch",
        "val_test_f1_patient",
    ]
    cols = [c for c in show if c in fold_df.columns]
    print(fold_df.loc[:, cols].to_string(index=False))
    if not oof_df.empty:
        print("-" * 72)
        print(oof_df.loc[:, [c for c in ("model", "n_patients", "f1_tile", "f1_patient") if c in oof_df.columns]].to_string(index=False))
    print("=" * 72)
