"""Mede, sem retreinar, o efeito de reagrupar os OOF já gravados.

O modo padrão é CPU: junta p_tumor, aplica top-k de entropia, peso por
p_tumor, calibração aninhada e a fusão Phikon + EfficientNet-B3.

--rescore usa GPU para inferir, com o best.pt de cada fold, os tiles de teste
cujo p_tumor cai entre o limiar novo e o Youden. Não retreina o BCSS nem as
cabeças PAM50. A UNI só entra quando existir predicoes_tile_oof.csv com 5 folds.

Saída: results/fast_eval/ (não mexe na tabela oficial).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from lib.aggregate import (
    aggregate_patients,
    attach_p_tumor,
    calibrate_oof_nested,
    late_fusion,
    p_tumor_map,
    soft_vote,
    train_priors_by_fold,
)
from lib.common import load_cfg, project_root
from lib.metrics import macro_f1, per_class_f1
from lib.split import load_folds


PHIKON_SOFT_F1_REFERENCE = 0.3313804902380914


def _oof_paths() -> dict[str, Path]:
    from lib.aggregate import pred_csv_map
    from lib.split import PROTOCOL_CV

    return pred_csv_map(protocol=PROTOCOL_CV)


def _youden(cfg: dict) -> float:
    raw = (cfg.get("paths") or {}).get("cascata_threshold")
    path = project_root() / str(raw or "results/cascata/checkpoints/threshold.json")
    if path.is_file():
        blob = json.loads(path.read_text(encoding="utf-8"))
        return float(blob.get("threshold") or blob.get("val", {}).get("threshold"))
    return 0.9227960109710693


def _mean_val_f1(model: str) -> float | None:
    root = project_root() / "results" / "checkpoints" / model
    scores = []
    for path in sorted(root.glob("fold*/train_summary.json")):
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if blob.get("best_val_f1") is not None:
            scores.append(float(blob["best_val_f1"]))
    if len(scores) < 5:
        return None
    return float(np.mean(scores))


def _metric_row(
    name: str,
    variant: str,
    patients: pd.DataFrame,
    class_names: list[str],
    *,
    n_tiles: int,
    note: str = "",
) -> dict:
    yt = patients["y_true"].astype(int)
    yp = patients["y_pred_soft"].astype(int)
    n_classes = len(class_names)
    row = {
        "model": name,
        "variant": variant,
        "n_patients": int(patients["patient_id"].nunique()) if len(patients) else 0,
        "n_folds": int(patients["fold"].nunique()) if "fold" in patients.columns and len(patients) else 0,
        "n_tiles": int(n_tiles),
        "acc": float((yt.to_numpy() == yp.to_numpy()).mean()) if len(patients) else 0.0,
        "f1_macro": macro_f1(yt, yp, n_classes),
        "note": note,
    }
    per = per_class_f1(yt, yp, class_names) if len(patients) else {}
    for key, value in per.items():
        row[f"f1_{key}"] = value
    return row


def _coverage(oof_keys: set[str], youden: float, thresholds: list[float]) -> pd.DataFrame:
    rows = []
    mapping = p_tumor_map()
    for thr in thresholds:
        n_band = 0
        n_below = 0
        for key, score in mapping.items():
            if key in oof_keys:
                continue
            if float(score) < float(thr):
                n_below += 1
            elif float(score) < float(youden):
                n_band += 1
        rows.append(
            {
                "threshold": float(thr),
                "youden": float(youden),
                "tiles_no_cache": int(len(mapping)),
                "tiles_ja_no_oof": int(len(oof_keys)),
                "tiles_na_faixa_sem_predicao": int(n_band),
                "tiles_abaixo_do_limiar_novo_sem_predicao": int(n_below),
            }
        )
    return pd.DataFrame(rows)


def _variants(df: pd.DataFrame, n_classes: int) -> list[tuple[str, pd.DataFrame]]:
    return [
        ("soft_vote", soft_vote(df, n_classes)),
        ("topk_entropy_25", aggregate_patients(df, n_classes, method="topk_entropy", top_k_percent=0.25)),
        ("topk_entropy_30", aggregate_patients(df, n_classes, method="topk_entropy", top_k_percent=0.30)),
        ("ptumor_weighted", aggregate_patients(df, n_classes, method="ptumor_weighted")),
        ("topk_ptumor_30", aggregate_patients(df, n_classes, method="topk_ptumor", top_k_percent=0.30)),
    ]


def _eval_models(cfg: dict, paths: dict[str, Path], class_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    n_classes = len(class_names)
    folds = load_folds(cfg)
    rows = []
    patients_by_model: dict[str, pd.DataFrame] = {}
    warnings = []
    for name, path in paths.items():
        tiles = attach_p_tumor(pd.read_csv(path))
        n_patients = int(tiles["patient_id"].nunique())
        n_folds = int(tiles["fold"].nunique()) if "fold" in tiles.columns else 0
        if n_folds < 5:
            warnings.append(f"{name}: OOF com {n_folds} folds e {n_patients} pacientes — fora da fusão.")
            continue
        if n_patients < 2:
            warnings.append(f"{name}: OOF com {n_patients} pacientes.")
        priors = None
        for variant, patients in _variants(tiles, n_classes):
            rows.append(_metric_row(name, variant, patients, class_names, n_tiles=len(tiles)))
            if variant == "topk_ptumor_30" and "fold" in patients.columns:
                if priors is None:
                    label_map = {
                        str(pid): int(y)
                        for pid, y in zip(patients["patient_id"].astype(str), patients["y_true"].astype(int))
                    }
                    priors = train_priors_by_fold(folds, label_map, n_classes)
                calibrated, chosen = calibrate_oof_nested(patients, priors, n_classes)
                note = "; ".join(
                    f"fold{c['fold']}:T={c['temperature']},tau={c['tau']}" for c in chosen
                )
                rows.append(
                    _metric_row(
                        name,
                        "topk_ptumor_30_oof_nested",
                        calibrated,
                        class_names,
                        n_tiles=len(tiles),
                        note=note,
                    )
                )
            if variant in ("soft_vote", "topk_ptumor_30"):
                patients_by_model[f"{name}:{variant}"] = patients
        soft = next(r["f1_macro"] for r in rows if r["model"] == name and r["variant"] == "soft_vote")
        print(f"[fast] {name}: {n_patients} pacientes, {n_folds} folds, {len(tiles)} tiles. soft_vote F1={soft:.4f}")
    for msg in warnings:
        print(f"[fast] AVISO: {msg}")
    return pd.DataFrame(rows), pd.DataFrame({"aviso": warnings}) if warnings else pd.DataFrame(columns=["aviso"]), patients_by_model


def _fuse(patients_by_model: dict[str, pd.DataFrame], class_names: list[str], cfg: dict) -> list[dict]:
    n_classes = len(class_names)
    wanted = [str(m) for m in ((cfg.get("aggregate") or {}).get("fusion_models") or ["phikon", "efficientnet_b3"])]
    rows = []
    for variant in ("soft_vote", "topk_ptumor_30"):
        frames = {}
        missing = []
        for name in wanted:
            key = f"{name}:{variant}"
            if key in patients_by_model:
                frames[name] = patients_by_model[key]
            else:
                missing.append(name)
        if "uni" in missing:
            print("[fast] AVISO: UNI fica de fora da fusão até existir predicoes_tile_oof.csv com 5 folds.")
        if len(frames) < 2:
            print(f"[fast] AVISO: fusão {variant} não corre. Presentes: {sorted(frames)}. Em falta: {missing}.")
            continue
        fused, skipped = late_fusion(frames, n_classes)
        names = "+".join(sorted(frames))
        note = f"pesos iguais; recusados={skipped or '-'}"
        rows.append(_metric_row(f"fusao[{names}]", variant, fused, class_names, n_tiles=0, note=note))
        weights = {}
        for name in frames:
            score = _mean_val_f1(name)
            if score is None:
                weights = {}
                break
            weights[name] = score
        if weights:
            fused_w, skipped_w = late_fusion(frames, n_classes, weights=weights)
            detail = ", ".join(f"{k}={v:.4f}" for k, v in sorted(weights.items()))
            rows.append(
                _metric_row(
                    f"fusao_val[{names}]",
                    variant,
                    fused_w,
                    class_names,
                    n_tiles=0,
                    note=f"pesos pelo val_f1 médio ({detail}); recusados={skipped_w or '-'}",
                )
            )
        else:
            print(f"[fast] AVISO: fusão ponderada por val_f1 indisponível em {variant} (faltam 5 train_summary.json).")
    return rows


def _batch_for(cfg: dict, model: str) -> int:
    if model in ("phikon", "uni"):
        return int((cfg.get(model) or {}).get("batch_size") or 4)
    table = (cfg.get("cnn") or {}).get("batch_size_by_model") or {}
    return int(table.get(model) or 8)


def _load_model(cfg: dict, model: str, ckpt: Path, device):
    if model in ("phikon", "uni"):
        from lib.train_probe import load_probe

        return load_probe(cfg, ckpt, device, section=model)
    from lib.train_cnn import load_trained_model

    return load_trained_model(cfg, model, ckpt, device)


def _rescore_one(cfg: dict, model: str, band: pd.DataFrame, class_names: list[str], dest: Path) -> pd.DataFrame:
    """Infere a faixa nova, fold a fold, e devolve o OOF alargado."""
    import torch

    from lib.datasets import make_loader
    from lib.engine import channels_last_enabled, eval_loader, get_device

    device = get_device()
    root = project_root() / "results" / "checkpoints" / model
    oof_path = root / "predicoes_tile_oof.csv"
    base = pd.read_csv(oof_path)
    pieces = [base]
    bs = _batch_for(cfg, model)
    use_cl = channels_last_enabled(cfg, "cnn") and model not in ("phikon", "uni")
    n_classes = len(class_names)
    for fold, g in band.groupby(band["fold"].astype(int), sort=True):
        ckpt = root / f"fold{int(fold)}" / "best.pt"
        if not ckpt.is_file():
            print(f"[rescore] {model} fold{int(fold)}: best.pt ausente, faixa deste fold fica de fora.")
            continue
        work = g.rename(columns={"label_idx": "label_idx"}).copy()
        work["label_idx"] = work["label_idx"].astype(int)
        loader = make_loader(work, cfg, is_training=False, batch_size=bs, shuffle=False)
        net = _load_model(cfg, model, ckpt, device)
        pred = eval_loader(
            net,
            loader,
            device,
            n_classes=n_classes,
            desc=f"{model} rescore fold{int(fold)}",
            channels_last=use_cl,
        )
        frame = pd.DataFrame(
            {
                "path": pred["paths"],
                "patient_id": pred["patients"],
                "y_true": pred["y_true"],
                "y_pred": pred["y_pred"],
                "fold": int(fold),
            }
        )
        for c in range(n_classes):
            frame[f"y_prob_{c}"] = pred["y_prob"][:, c] if pred["y_prob"].size else []
        pieces.append(frame)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[rescore] {model} fold{int(fold)}: {len(frame)} tiles novos.")
    widened = attach_p_tumor(pd.concat(pieces, ignore_index=True))
    widened.to_csv(dest, index=False, encoding="utf-8-sig")
    return widened


def run_rescore(cfg: dict, thresholds: list[float], models: list[str], class_names: list[str]) -> pd.DataFrame:
    from lib.aggregate import _norm_path

    youden = _youden(cfg)
    qc_path = project_root() / str((cfg.get("paths") or {}).get("qc_manifest") or "results/manifests/tiles_manifest_qc.csv")
    cache_path = project_root() / "results" / "manifests" / "tumor" / "p_tumor_cache.csv"
    qc = pd.read_csv(qc_path, usecols=["path", "patient_id", "label_idx"])
    cache = pd.read_csv(cache_path, usecols=["path", "p_tumor"])
    qc["_key"] = qc["path"].astype(str).map(_norm_path)
    cache["_key"] = cache["path"].astype(str).map(_norm_path)
    merged = qc.merge(cache[["_key", "p_tumor"]], on="_key", how="inner")
    folds = load_folds(cfg)
    test = folds.loc[folds["role"].astype(str).str.lower() == "test", ["patient_id", "fold"]].copy()
    test["patient_id"] = test["patient_id"].astype(str)
    merged["patient_id"] = merged["patient_id"].astype(str)
    merged = merged.merge(test, on="patient_id", how="inner")
    out_dir = project_root() / "results" / "fast_eval" / "rescore"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    n_classes = len(class_names)
    for model in models:
        oof_path = project_root() / "results" / "checkpoints" / model / "predicoes_tile_oof.csv"
        if not oof_path.is_file():
            print(f"[rescore] {model}: sem OOF, ignorado.")
            continue
        oof = pd.read_csv(oof_path, usecols=["path", "fold"])
        if int(oof["fold"].nunique()) < 5:
            print(f"[rescore] {model}: OOF incompleto, ignorado.")
            continue
        known = set(oof["path"].astype(str).map(_norm_path))
        for thr in thresholds:
            band = merged.loc[
                (~merged["_key"].isin(known))
                & (merged["p_tumor"] >= float(thr))
                & (merged["p_tumor"] < float(youden))
            ].copy()
            print(f"[rescore] {model} limiar {thr}: {len(band)} tiles entre {thr} e {youden:.3f}.")
            dest = out_dir / f"{model}_thr{thr:.2f}_tiles.csv"
            widened = _rescore_one(cfg, model, band, class_names, dest)
            for variant, patients in _variants(widened, n_classes):
                rows.append(
                    _metric_row(
                        model,
                        f"{variant}@thr{thr:.2f}",
                        patients,
                        class_names,
                        n_tiles=len(widened),
                        note=f"oof+faixa [{thr}, {youden:.3f})",
                    )
                )
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(out_dir / "resumo.csv", index=False, encoding="utf-8-sig")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliação rápida das agregações PAM50, sem retreino.")
    parser.add_argument("--rescore", action="store_true", help="Infere a faixa de p_tumor ainda não predita.")
    parser.add_argument("--thresholds", nargs="*", type=float, default=[0.55, 0.65])
    parser.add_argument("--models", nargs="*", default=None, help="Restringe os modelos. Default: OOF completos.")
    args = parser.parse_args()

    cfg = load_cfg(apply_runtime=bool(args.rescore), persist=False)
    class_names = list(cfg.get("class_names") or [])
    paths = _oof_paths()
    if args.models:
        paths = {k: v for k, v in paths.items() if k in set(args.models)}
    if not paths:
        raise SystemExit("Nenhum predicoes_tile_oof.csv encontrado.")

    out_dir = project_root() / "results" / "fast_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    youden = _youden(cfg)

    # A cobertura usa a união dos paths já preditos (o universo filtrado).
    from lib.aggregate import _norm_path

    union: set[str] = set()
    for path in paths.values():
        col = pd.read_csv(path, usecols=["path"])
        union.update(col["path"].astype(str).map(_norm_path))
    cover = _coverage(union, youden, list(args.thresholds))
    cover.to_csv(out_dir / "cobertura_limiar.csv", index=False, encoding="utf-8-sig")
    print(cover.to_string(index=False))

    table, _warn, patients = _eval_models(cfg, paths, class_names)
    table = pd.concat([table, pd.DataFrame(_fuse(patients, class_names, cfg))], ignore_index=True)
    table.to_csv(out_dir / "resumo.csv", index=False, encoding="utf-8-sig")
    per_cols = [c for c in table.columns if c.startswith("f1_") and c != "f1_macro"]
    table.loc[:, ["model", "variant", "n_patients", "acc", "f1_macro", *per_cols]].to_csv(
        out_dir / "por_classe.csv", index=False, encoding="utf-8-sig"
    )
    print(table.loc[:, ["model", "variant", "n_patients", "n_folds", "acc", "f1_macro"]].to_string(index=False))

    phikon = table.loc[(table["model"] == "phikon") & (table["variant"] == "soft_vote")]
    if phikon.empty:
        raise SystemExit("Phikon soft_vote ausente — o OOF não foi lido.")
    got = float(phikon["f1_macro"].iloc[0])
    if abs(got - PHIKON_SOFT_F1_REFERENCE) > 1e-6:
        raise SystemExit(
            f"Phikon soft_vote F1={got:.6f} difere da referência {PHIKON_SOFT_F1_REFERENCE:.6f}. "
            "A agregação nova não reproduz o voto mole antigo."
        )
    print(f"[fast] Phikon soft_vote reproduzido: F1-macro={got:.4f} em {int(phikon['n_patients'].iloc[0])} pacientes.")

    if args.rescore:
        models = list(args.models) if args.models else [m for m, p in paths.items() if p.is_file()]
        rescored = run_rescore(cfg, list(args.thresholds), models, class_names)
        if len(rescored):
            print(rescored.loc[:, ["model", "variant", "n_patients", "acc", "f1_macro"]].to_string(index=False))


if __name__ == "__main__":
    main()
