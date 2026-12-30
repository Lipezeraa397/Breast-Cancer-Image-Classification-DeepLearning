"""Uma execução, um diretório, sem sobrescrever resultado e sem F1 no treino."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.artigo.env import collect_env
from lib.artigo.io import artigo_root, commit_new, open_run, write_json_once
from lib.artigo.manifest import build_manifest_frame, read_qc_frame
from lib.artigo.metrics import (
    average_seeds,
    confusion_frame,
    contrast_table,
    load_oof,
    majority_row,
    site_table,
    summarize_model,
)
from lib.artigo.protocol import (
    CLASS_NAMES,
    PRIMARY_MODELS,
    ProtocolError,
    assert_locked,
    checklist,
    limitations,
    load_artigo_cfg,
    public_export_blockers,
)
from lib.artigo.splits import assert_splits, make_repeated_splits, patient_table

Cfg = dict[str, Any]
ALL_STAGES = (
    "env",
    "manifest",
    "splits",
    "extract",
    "aggregators",
    "cnn",
    "metrics",
    "robustness",
    "permutation",
    "attention",
    "sensitivity",
)


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        return
    write_json_once(path, payload)


def stage_env(cfg: Cfg, run: Path) -> dict[str, Any]:
    payload = collect_env(cfg)
    _write_json(run / "env.json", payload)
    _write_json(run / "limitacoes.json", {"itens": limitations()})
    _write_json(run / "checklist.json", {"itens": checklist()})
    return {"env": str(run / "env.json")}


def stage_manifest(cfg: Cfg, run: Path) -> dict[str, Any]:
    dest = run / "manifest.parquet"
    summary_path = run / "qc_summary.json"
    if dest.exists() and summary_path.exists():
        return {"manifest": str(dest), "reused": True}
    frame, summary = build_manifest_frame(cfg, hash_files=bool(cfg["runtime"]["hash_tiles"]))
    if bool(cfg["runtime"]["require_hashes"]) and not summary["hashes_complete"]:
        raise ProtocolError("o protocolo pede o hash de cada tile antes de seguir")
    tmp = run / "manifest.partial.parquet"
    frame.to_parquet(tmp, index=False)
    commit_new(tmp, dest)
    _write_json(summary_path, summary)
    return {"manifest": str(dest), "sha256": summary["manifest_sha256"], "hashes_complete": summary["hashes_complete"]}


def _patients_from_run(cfg: Cfg, run: Path) -> pd.DataFrame:
    manifest = run / "manifest.parquet"
    if manifest.exists():
        frame = pd.read_parquet(manifest)
    else:
        frame = read_qc_frame(cfg)
        from lib.artigo.manifest import assert_universe

        assert_universe(frame, cfg)
    return patient_table(frame)


def stage_splits(cfg: Cfg, run: Path) -> dict[str, Any]:
    dest = run / "splits.json"
    patients = _patients_from_run(cfg, run)
    if dest.exists():
        import json

        spec = json.loads(dest.read_text(encoding="utf-8"))
        assert_splits(spec, patients, allow_fallback=False)
        return {"splits": str(dest), "reused": True}
    spec = make_repeated_splits(
        patients,
        outer_folds=int(cfg["splits"]["outer_folds"]),
        inner_folds=int(cfg["splits"]["inner_folds"]),
        seeds=list(cfg["splits"]["seeds"]),
        stratify=str(cfg["splits"]["stratify"]),
        fallback=str(cfg["splits"]["fallback_stratify"]),
        allow_fallback=bool(cfg["splits"]["allow_fallback_on_full_cohort"]),
    )
    write_json_once(dest, spec)
    return {
        "splits": str(dest),
        "repetitions": len(spec["repetitions"]),
        "test_fold_size": len(spec["repetitions"][0]["folds"][0]["test"]),
    }


def stage_extract(cfg: Cfg, run: Path) -> dict[str, Any]:
    from lib.artigo.features import extract_cohort

    import json

    summary = json.loads((run / "qc_summary.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(run / "manifest.parquet")
    reports = []
    for name in cfg["extractors"]["primary"]:
        cache = artigo_root(cfg) / "feature_cache" / name / summary["manifest_sha256"][:16]
        reports.append(
            extract_cohort(
                cfg,
                frame,
                extractor=name,
                cache_dir=cache,
                batch_size=int((cfg["runtime"].get("extract_batch") or {}).get(name) or 1),
            )
        )
    return {"extract": reports}


def stage_aggregators(cfg: Cfg, run: Path) -> dict[str, Any]:
    import json

    from lib.artigo.aggregators import run_aggregator
    from lib.artigo.features import FeatureStore

    spec = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    patients = _patients_from_run(cfg, run)
    summary = json.loads((run / "qc_summary.json").read_text(encoding="utf-8"))
    done = []
    for extractor in cfg["extractors"]["primary"]:
        cache = artigo_root(cfg) / "feature_cache" / extractor / summary["manifest_sha256"][:16]
        store = FeatureStore(root=cache, expected_dim=int(cfg["extractors"][extractor]["dim"]))
        store.assert_patients(sorted(patients["patient_id"].astype(str)))
        for family in ("logreg", "mlp", "abmil"):
            run_aggregator(
                cfg=cfg,
                family=family,
                extractor=extractor,
                store=store,
                patients=patients,
                splits=spec,
                out_dir=run / "oof",
            )
            done.append(f"{extractor}_{family}")
    return {"aggregators": done}


def stage_cnn(cfg: Cfg, run: Path) -> dict[str, Any]:
    import json

    from lib.artigo.cnn import run_cnn

    spec = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    tiles = pd.read_parquet(run / "manifest.parquet")
    done = []
    for mode in cfg["cnn"]["modes"]:
        run_cnn(cfg=cfg, mode=mode, tiles=tiles, splits=spec, out_dir=run / "oof")
        done.append(f"resnet50_{mode}")
    return {"cnn": done}


def stage_metrics(cfg: Cfg, run: Path) -> dict[str, Any]:
    if (run / "metricas.csv").exists() or (run / "tabela_artigo.csv").exists():
        raise ProtocolError("as métricas já foram gravadas nesta execução")
    patients = _patients_from_run(cfg, run)
    support = patients["pam50"].value_counts().to_dict()
    rows = []
    averaged = {}
    present = []
    for model in PRIMARY_MODELS:
        folder = run / "oof" / model
        if not folder.exists():
            continue
        oof = load_oof(run / "oof", model)
        row, table = summarize_model(
            oof,
            bootstrap_n=int(cfg["statistics"]["bootstrap_n"]),
            seed=int(cfg["statistics"]["bootstrap_seed"]),
            support=support,
        )
        table["model"] = model
        rows.append(row)
        averaged[model] = table
        present.append(model)
        confusion_frame(table).to_csv(run / "oof" / model / "confusao.csv", lineterminator="\n")
    if not rows:
        raise ProtocolError("não há OOF para calcular métricas")
    ref = next(iter(averaged.values()))
    rows.append(
        majority_row(
            ref["y_true"].to_numpy(),
            majority_index=CLASS_NAMES.index(cfg["metric"]["majority_reference"]),
            bootstrap_n=int(cfg["statistics"]["bootstrap_n"]),
            seed=int(cfg["statistics"]["bootstrap_seed"]),
        )
    )
    table = pd.DataFrame(rows)
    table_path = run / "metricas.csv"
    article = run / "tabela_artigo.csv"
    if table_path.exists() or article.exists():
        raise ProtocolError("as métricas já foram gravadas nesta execução")
    table.to_csv(table_path, index=False, lineterminator="\n")
    keep = [
        "modelo",
        "n_pacientes",
        "f1_macro",
        "f1_ic_inf",
        "f1_ic_sup",
        "acuracia_balanceada",
        "mcc",
        "f1_semente_media",
        "f1_semente_dp",
        "nota_instabilidade",
    ] + [f"f1_{name}" for name in ("Basal", "Her2", "LumA", "LumB", "Normal")]
    table.loc[:, [col for col in keep if col in table.columns]].to_csv(article, index=False, lineterminator="\n")
    sites = []
    for model, frame in averaged.items():
        part = site_table(frame, patients)
        part["modelo"] = model
        sites.append(part)
    if sites:
        pd.concat(sites, ignore_index=True).to_csv(run / "por_sitio.csv", index=False, lineterminator="\n")
    if set(PRIMARY_MODELS) <= set(present):
        contrast_table(
            averaged,
            n=int(cfg["statistics"]["bootstrap_n"]),
            seed=int(cfg["statistics"]["bootstrap_seed"]),
        ).to_csv(run / "contrastes.csv", index=False, lineterminator="\n")
    return {"metricas": str(table_path), "modelos": present}


def stage_robustness(cfg: Cfg, run: Path) -> dict[str, Any]:
    from lib.artigo.robustness import mcnemar_family, robustness_pairs

    folder = run / "oof_corrupcao"
    pairs = robustness_pairs()
    ready = folder.is_dir() and all((folder / model / f"{mode}.csv").is_file() for model, mode in pairs)
    if not ready:
        _write_json(
            run / "robustez_pendente.json",
            {
                "estado": "especificado_nao_executado",
                "familia": "4 modelos x 3 fundos = 12 testes de McNemar, Holm à parte dos contrastes",
                "fundos": list(cfg["background"]["modes"]),
                "nota": "O fundo é aplicado só no teste, com o modelo já treinado em tile limpo.",
            },
        )
        return {"robustez": "pendente"}
    if (run / "robustez.csv").exists():
        raise ProtocolError("robustez.csv já existe nesta execução")
    clean = {}
    corrupted = {}
    for model, mode in pairs:
        if model not in clean:
            clean[model] = average_seeds(load_oof(run / "oof", model))
        corrupted[(model, mode)] = pd.read_csv(folder / model / f"{mode}.csv")
    table = mcnemar_family(clean, corrupted)
    table.to_csv(run / "robustez.csv", index=False, lineterminator="\n")
    return {"robustez": str(run / "robustez.csv")}


def stage_permutation(cfg: Cfg, run: Path) -> dict[str, Any]:
    from lib.artigo.features import FeatureStore
    from lib.artigo.permutation import run_permutation

    import json

    metrics = pd.read_csv(run / "metricas.csv")
    summary = json.loads((run / "qc_summary.json").read_text(encoding="utf-8"))
    patients = _patients_from_run(cfg, run)
    done = []
    families = ("logreg", "mlp", "abmil")
    for extractor in cfg["extractors"]["primary"]:
        cache = artigo_root(cfg) / "feature_cache" / extractor / summary["manifest_sha256"][:16]
        store = FeatureStore(root=cache, expected_dim=int(cfg["extractors"][extractor]["dim"]))
        for family in families:
            model = f"{extractor}_{family}"
            observed = float(metrics.loc[metrics["modelo"] == model, "f1_macro"].iloc[0])
            run_permutation(
                cfg=cfg,
                patients=patients,
                store=store,
                observed=observed,
                out_dir=run / "permutacao" / model,
                family=family,
                extractor=extractor,
                n=int(cfg["statistics"]["permutation_n"]),
                exploratory=False,
            )
            done.append(model)
    return {
        "permutacao": done,
        "cnn_incluida": bool(cfg["statistics"]["permutation_includes_cnn"]),
    }


def stage_attention(cfg: Cfg, run: Path) -> dict[str, Any]:
    import json

    import torch

    from lib.artigo.aggregators import GatedABMIL
    from lib.artigo.attention import review_sample, top_tiles
    from lib.artigo.features import FeatureStore, prepare_bag
    from lib.artigo.metrics import average_seeds, load_oof

    summary = json.loads((run / "qc_summary.json").read_text(encoding="utf-8"))
    spec = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    seed = int(cfg["splits"]["seeds"][0])
    rep = next(item for item in spec["repetitions"] if int(item["seed"]) == seed)
    written = []
    for extractor in cfg["extractors"]["primary"]:
        model_name = f"{extractor}_abmil"
        cache = artigo_root(cfg) / "feature_cache" / extractor / summary["manifest_sha256"][:16]
        store = FeatureStore(root=cache, expected_dim=int(cfg["extractors"][extractor]["dim"]))
        top_rows = []
        for fold in rep["folds"]:
            ckpts = sorted((run / "oof" / model_name / "checkpoints").glob(f"seed{seed}_fold{fold['fold']}_init*.pt"))
            if not ckpts:
                raise ProtocolError(f"sem checkpoint de atenção para {model_name} fold {fold['fold']}")
            loaded = []
            for path in ckpts:
                payload = torch.load(path, map_location="cpu", weights_only=False)
                hp = payload["hp"]
                model = GatedABMIL(int(payload["dim"]), int(hp["attn_dim"]), len(CLASS_NAMES), float(hp["dropout"]))
                model.load_state_dict(payload["state_dict"])
                model.eval()
                loaded.append(model)
            for pid in fold["test"]:
                bag = prepare_bag(store.load(pid), l2=True)
                tiles = store.tile_ids(pid)
                weights = []
                with torch.no_grad():
                    for model in loaded:
                        _logits, attn = model(torch.from_numpy(bag))
                        weights.append(attn.cpu().numpy())
                mean_w = np.mean(np.stack(weights, axis=0), axis=0)
                top = top_tiles(mean_w, tiles, k=8)
                top.insert(0, "patient_id", pid)
                top_rows.append(top)
        table = pd.concat(top_rows, ignore_index=True)
        dest = run / "figuras" / "atencao" / f"{model_name}_top.csv"
        if dest.exists():
            raise ProtocolError(f"recusa sobrescrever {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(dest, index=False, lineterminator="\n")
        averaged = average_seeds(load_oof(run / "oof", model_name))
        review = averaged.copy()
        review["confidence"] = review[[f"p{i}" for i in range(len(CLASS_NAMES))]].max(axis=1)
        ficha, chave = review_sample(review)
        ficha.to_csv(run / "figuras" / "atencao" / f"{model_name}_ficha.csv", index=False, lineterminator="\n")
        chave.to_csv(run / "figuras" / "atencao" / f"{model_name}_chave.csv", index=False, lineterminator="\n")
        written.append(model_name)
    _write_json(
        run / "figuras" / "atencao" / "leitura.json",
        {"nota": "Ilustração até a revisão cega. A ficha não leva rótulo; a chave fica separada."},
    )
    return {"atencao": written}


def stage_sensitivity(cfg: Cfg, run: Path) -> dict[str, Any]:
    import json

    from lib.artigo.aggregators import run_aggregator
    from lib.artigo.features import FeatureStore
    from lib.artigo.manifest import data_root
    from lib.artigo.sensitivity import (
        SliceStore,
        apply_tumor_threshold,
        fixed_from_selection,
        load_youden,
        p_tumor_by_relative,
        restrict_splits,
    )
    from lib.artigo.splits import patient_table

    if not bool(cfg["sensitivity"]["reuse_primary_hyperparams"]):
        raise ProtocolError("a sensibilidade não pode reescolher hiperparâmetros")
    if cfg["sensitivity"]["empty_bag"] != "exclude":
        raise ProtocolError("saco vazio na sensibilidade é exclusão, sem restauração")
    root = Path(cfg["_project_root"])
    threshold = load_youden(root / cfg["sensitivity"]["threshold_json"])
    scores = p_tumor_by_relative(root / cfg["sensitivity"]["p_tumor_cache"], data_root(cfg))
    frame = pd.read_parquet(run / "manifest.parquet")
    kept, dropped = apply_tumor_threshold(frame, scores, threshold)
    _write_json(
        run / "sensibilidade_excluidos.json",
        {"limiar": threshold, "n_excluidos": len(dropped), "pacientes": dropped, "restauro": False},
    )
    spec = restrict_splits(json.loads((run / "splits.json").read_text(encoding="utf-8")), set(kept["patient_id"].astype(str)))
    patients = patient_table(kept)
    summary = json.loads((run / "qc_summary.json").read_text(encoding="utf-8"))
    done = []
    for extractor in cfg["extractors"]["primary"]:
        cache = artigo_root(cfg) / "feature_cache" / extractor / summary["manifest_sha256"][:16]
        base = FeatureStore(root=cache, expected_dim=int(cfg["extractors"][extractor]["dim"]))
        keep = {
            pid: set(group["tile_path"].astype(str))
            for pid, group in kept.groupby(kept["patient_id"].astype(str))
        }
        store = SliceStore(base, keep)
        for family in ("logreg", "mlp", "abmil"):
            model = f"{extractor}_{family}"
            run_aggregator(
                cfg=cfg,
                family=family,
                extractor=extractor,
                store=store,
                patients=patients,
                splits=spec,
                out_dir=run / "sensibilidade",
                fixed=fixed_from_selection(run / "oof", model),
            )
            done.append(model)
    return {"sensibilidade": done, "excluidos": len(dropped)}


def export_public(run: Path, dest: Path) -> list[str]:
    """Copia só a lista branca. Pesos, embeddings e tiles ficam de fora."""
    names = [path.name for path in Path(run).iterdir() if path.is_file()]
    blocked = public_export_blockers(names)
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in names:
        if name in blocked:
            continue
        target = dest / name
        if target.exists():
            raise ProtocolError(f"recusa sobrescrever {target}")
        target.write_bytes((Path(run) / name).read_bytes())
        copied.append(name)
    return copied


def run(
    stages: list[str] | None = None,
    *,
    resume: str | None = None,
    cfg_path: str | None = None,
) -> dict[str, Any]:
    cfg = load_artigo_cfg(Path(cfg_path) if cfg_path else None)
    assert_locked(cfg)
    try:
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    run_dir = open_run(cfg, resume=Path(resume) if resume else None)
    chosen = list(stages or ALL_STAGES)
    unknown = [name for name in chosen if name not in ALL_STAGES]
    if unknown:
        raise ProtocolError(f"etapa desconhecida: {unknown}")
    report: dict[str, Any] = {"run": str(run_dir)}
    dispatch = {
        "env": stage_env,
        "manifest": stage_manifest,
        "splits": stage_splits,
        "extract": stage_extract,
        "aggregators": stage_aggregators,
        "cnn": stage_cnn,
        "metrics": stage_metrics,
        "robustness": stage_robustness,
        "permutation": stage_permutation,
        "attention": stage_attention,
        "sensitivity": stage_sensitivity,
    }
    for name in chosen:
        report[name] = dispatch[name](cfg, run_dir)
    return report
