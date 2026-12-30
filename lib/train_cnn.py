"""Etapa 04 — fine-tune das 4 CNNs ImageNet (um loop, não quatro libs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch

from lib.common import apply_torch_runtime, progress, project_root
from lib.hw_monitor import aggregate_stage_hardware, collect_csv_paths, spec_from_cfg
from lib.datasets import cap_df, load_universe, make_balanced_sampler, make_loader, subset_split
from lib.engine import (
    WarmupCosine,
    assert_resume_allowed,
    build_criterion,
    ckpt_paths,
    consolidate_oof_predictions,
    fit,
    get_device,
    is_training_complete,
    load_train_summary,
    read_last_epoch,
    train_fingerprint,
)
from lib.models import backbone_parameters, build_model, head_parameters, normalize_model_key
from lib.split import (
    PROTOCOL_CV,
    apply_fold,
    assert_patient_exclusive_splits,
    load_folds,
    n_folds_available,
    split_protocol,
)

Cfg = dict[str, Any]


def _batch_for(cfg: Cfg, mk: str) -> tuple[int, int]:
    cnn = cfg.get("cnn") or {}
    micro = cnn.get("batch_size_by_model") or {}
    acc = cnn.get("accumulate_grad_by_model") or {}
    bs = int(micro.get(mk, 8))
    accum = int(acc.get(mk, 1) or 1)
    return bs, max(1, accum)


def _print_cnn_report(results: dict) -> None:
    print("=" * 64)
    print("04 - TREINO CNNs ImageNet")
    print("=" * 64)
    proto = str(results.get("protocol") or PROTOCOL_CV)
    print(f"Protocolo: {'validacao cruzada (OOF)' if proto == PROTOCOL_CV else 'hold-out'}")
    models = results.get("models") or {}
    for mk, row in models.items():
        if proto == PROTOCOL_CV:
            per = row.get("folds") or {}
            print(f"  {mk:16}  folds={len(per)}  val_f1_medio={row.get('mean_best_val_f1')}")
            for fi in sorted(per, key=lambda k: int(k)):
                r = per[fi]
                flag = "REUSADO" if r.get("reused") else "ok"
                print(
                    f"    fold {fi}  {flag:8}  best_val_f1={r.get('best_val_f1')}  "
                    f"ep={r.get('best_epoch')}  test_f1_tile={r.get('test_f1_tile')}  "
                    f"test_acc_tile={r.get('test_acc_tile')}  test_f1_pac={r.get('test_f1_patient')}"
                )
            if row.get("oof_path"):
                print(
                    f"    OOF: {row.get('oof_n_patients')} pacientes, {row.get('oof_n_tiles')} tiles, "
                    f"F1-tile={row.get('oof_f1_tile')}  acc-tile={row.get('oof_acc_tile')}"
                )
                print(f"    preds {row['oof_path']}")
            else:
                print("    OOF: pendente — faltam folds")
        else:
            flag = "REUSADO" if row.get("reused") else "ok"
            print(
                f"  {mk:16}  {flag:8}  best_val_f1={row.get('best_val_f1')}  "
                f"ep={row.get('best_epoch')}  test_f1_tile={row.get('test_f1_tile')}  "
                f"test_acc_tile={row.get('test_acc_tile')}  test_f1_pac={row.get('test_f1_patient')}"
            )
            if row.get("pred_csv"):
                print(f"    preds {row['pred_csv']}")
    print("=" * 64)


def train_one_model(
    cfg: Cfg,
    df,
    model_key: str,
    *,
    out_dir: Path,
    device,
    epochs: Optional[int] = None,
    max_tiles: Optional[int] = None,
    tiny: bool = False,
    force: bool = False,
    run_test: bool = True,
) -> dict[str, Any]:
    mk = "tiny" if tiny else normalize_model_key(model_key)
    cnn = cfg.get("cnn") or {}
    n_classes = int(cfg.get("num_classes") or 5)
    seed = int(cfg.get("seed") or 42)
    ep = int(epochs if epochs is not None else cnn.get("epochs") or 10)
    resume = bool(cnn.get("resume", True)) and not force
    fingerprint = train_fingerprint(cfg, "cnn")

    if (not force) and is_training_complete(out_dir, ep, fingerprint):
        print(f"[{mk}] checkpoint completo (>= {ep} épocas). Sem retreino.")
        summary = load_train_summary(out_dir)
        summary["model_key"] = mk
        summary["n_train"] = int(len(subset_split(df, "train")))
        summary["n_val"] = int(len(subset_split(df, "val")))
        summary["n_test"] = int(len(subset_split(df, "test")))
        return summary
    assert_resume_allowed(out_dir, fingerprint, force)

    train_df = cap_df(subset_split(df, "train"), max_tiles, seed)
    val_df = cap_df(subset_split(df, "val"), max_tiles, seed)
    test_df = cap_df(subset_split(df, "test"), max_tiles, seed)
    bs, accum = _batch_for(cfg, mk if not tiny else "resnet50")
    if tiny:
        bs = min(bs, 8)
    sampler = None
    if bool(cnn.get("use_weighted_sampler", False)) and len(train_df):
        sampler = make_balanced_sampler(train_df, seed)
    train_loader = make_loader(
        train_df, cfg, is_training=True, batch_size=bs, sampler=sampler, shuffle=sampler is None
    )
    val_loader = make_loader(val_df, cfg, is_training=False, batch_size=bs)
    test_loader = make_loader(test_df, cfg, is_training=False, batch_size=bs)

    model = build_model(
        "resnet50" if tiny else mk,
        n_classes,
        dropout=float(cnn.get("dropout") or 0.4),
        head_hidden=int(cnn.get("head_hidden") or 512),
        pretrained=False if tiny else bool(cnn.get("pretrained", True)),
        tiny=tiny,
    ).to(device)

    mk_opt = "resnet50" if tiny else mk
    lr = float(cnn.get("lr") or 5e-5)
    scale = float(cnn.get("backbone_lr_scale") or 0.1)
    wd = float(cnn.get("weight_decay") or 0.03)
    groups = [
        {"params": backbone_parameters(model, mk_opt), "lr": lr * scale},
        {"params": head_parameters(model, mk_opt), "lr": lr},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    warmup = int(cnn.get("warmup_epochs") or 0)
    sched = WarmupCosine(opt, warmup_epochs=warmup, total_epochs=ep)
    loss_name = str(cnn.get("loss") or "logit_adjust")
    if loss_name != "ce" and bool(cnn.get("use_class_weights", False)):
        print(f"[{mk}] use_class_weights ignorado porque loss={loss_name}.")
    patients = train_df.drop_duplicates("patient_id")
    criterion = build_criterion(
        loss=loss_name,
        patient_labels=patients["label_idx"].tolist() if len(patients) else [],
        num_classes=n_classes,
        tau=float(cnn.get("logit_adjust_tau") or 1.0),
        gamma=float(cnn.get("focal_gamma") or 2.0),
        use_class_weights=bool(cnn.get("use_class_weights", False)),
        tile_labels=train_df["label_idx"].tolist(),
        class_weight_power=float(cnn.get("class_weight_power") or 1.0),
        device=device,
    )

    result = fit(
        model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        out_dir=out_dir,
        device=device,
        model_key=mk,
        epochs=ep,
        optimizer=opt,
        scheduler=sched,
        criterion=criterion,
        n_classes=n_classes,
        accumulate=accum,
        force=force,
        resume=resume,
        checkpoint_metric=str(cnn.get("checkpoint_metric") or "val_f1_tile"),
        run_test=run_test,
        section="cnn",
        fingerprint=fingerprint,
    )
    result["n_train"] = int(len(train_df))
    result["n_val"] = int(len(val_df))
    result["n_test"] = int(len(test_df))
    result["micro_batch"] = bs
    result["accumulate"] = accum
    return result


def load_trained_model(cfg: Cfg, model_key: str, ckpt_path: Path, device, *, tiny: bool = False):
    cnn = cfg.get("cnn") or {}
    n_classes = int(cfg.get("num_classes") or 5)
    mk = normalize_model_key(model_key)
    model = build_model(
        "resnet50" if tiny else mk,
        n_classes,
        dropout=float(cnn.get("dropout") or 0.4),
        head_hidden=int(cnn.get("head_hidden") or 512),
        pretrained=False,
        tiny=tiny,
    ).to(device)
    blob = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def run_train_cnn(
    cfg: Cfg,
    model_name: str | None = None,
    *,
    force: bool = False,
    epochs: Optional[int] = None,
    extra_epochs: Optional[int] = None,
    only_folds: Optional[list[int]] = None,
) -> Cfg:
    """Treina uma rede ou, se model_name is None, cnn.model_order em sequência.

    Protocolo oficial = validação cruzada (`splits.protocol: cross_validation`):
    cada rede treina uma vez por fold, em `results/checkpoints/<modelo>/fold<k>/`,
    e as predições de teste dos folds são consolidadas em
    `predicoes_tile_oof.csv`. São 5 folds × 4 redes = 20 treinos; use
    `only_folds=[0, 1]` para dividir isso entre sessões.

    Tiles = tumor_f5. Resume a partir de last.pt. Batch/acum do perfil.
    Para continuar: suba cnn.epochs no YAML, passe epochs=, ou extra_epochs=k.
    Para recomeçar: force=True.
    """
    apply_torch_runtime(cfg)
    cnn = cfg.get("cnn") or {}
    order = list(cnn.get("model_order") or ["resnet50", "efficientnet_b3", "densenet161", "vgg19"])
    if model_name:
        order = [normalize_model_key(model_name)]
    df = load_universe(cfg)
    device = get_device()
    protocol = split_protocol(cfg)
    if protocol != PROTOCOL_CV:
        assert_patient_exclusive_splits(df)
    # Na validação cruzada a coluna `split` do manifesto é do hold-out legado e
    # será sobrescrita por `apply_fold`; a asserção que importa é a de cada fold.
    ckpt_root = project_root() / "results" / "checkpoints"

    folds_tab = None
    fold_ids: list[int] = []
    if protocol == PROTOCOL_CV:
        folds_tab = load_folds(cfg)
        total = n_folds_available(folds_tab)
        fold_ids = [int(f) for f in (only_folds if only_folds is not None else range(total))]
        bad = [f for f in fold_ids if f not in set(folds_tab["fold"].astype(int))]
        if bad:
            raise ValueError(f"folds inexistentes em folds.csv: {bad}")

    results: dict[str, Any] = {}
    n_steps = len(order) * (len(fold_ids) if protocol == PROTOCOL_CV else 1)
    etapa = progress(total=n_steps, desc="04 — treino CNNs")
    try:
        for mk in order:
            base_dir = ckpt_root / mk
            if protocol != PROTOCOL_CV:
                ep = int(epochs if epochs is not None else cnn.get("epochs") or 10)
                if extra_epochs:
                    done = read_last_epoch(ckpt_paths(base_dir)["last"])
                    ep = int(done) + int(extra_epochs)
                    print(f"[{mk}] extra_epochs={extra_epochs} → alvo {ep} (last={done})")
                res = train_one_model(
                    cfg, df, mk, out_dir=base_dir, device=device, epochs=ep, force=force
                )
                results[mk] = {k: v for k, v in res.items() if k != "history"}
                results[mk]["history"] = res.get("history")
                etapa.update(1)
            else:
                per_fold: dict[str, Any] = {}
                for fi in fold_ids:
                    fold_df = apply_fold(df, folds_tab, fi)
                    assert_patient_exclusive_splits(fold_df)
                    out_dir = base_dir / f"fold{fi}"
                    ep = int(epochs if epochs is not None else cnn.get("epochs") or 10)
                    if extra_epochs:
                        done = read_last_epoch(ckpt_paths(out_dir)["last"])
                        ep = int(done) + int(extra_epochs)
                        print(f"[{mk} fold{fi}] extra_epochs={extra_epochs} → alvo {ep} (last={done})")
                    res = train_one_model(
                        cfg,
                        fold_df,
                        mk,
                        out_dir=out_dir,
                        device=device,
                        epochs=ep,
                        force=force,
                    )
                    per_fold[str(fi)] = {k: v for k, v in res.items() if k != "history"}
                    per_fold[str(fi)]["history"] = res.get("history")
                    per_fold[str(fi)]["fold"] = int(fi)
                    if device.type == "cuda":
                        import torch as _t

                        _t.cuda.empty_cache()
                    etapa.update(1)
                vals = [
                    float(r.get("best_val_f1") or 0.0)
                    for r in per_fold.values()
                    if r.get("best_val_f1") is not None
                ]
                row: dict[str, Any] = {
                    "folds": per_fold,
                    "mean_best_val_f1": round(sum(vals) / len(vals), 4) if vals else None,
                }
                total = n_folds_available(folds_tab)
                if len(fold_ids) == total:
                    row.update(consolidate_oof_predictions(base_dir, fold_ids))
                else:
                    print(
                        f"[{mk}] só {len(fold_ids)} de {total} folds treinados; "
                        "OOF não consolidado (rode os folds restantes)."
                    )
                results[mk] = row
            if device.type == "cuda":
                import torch as _t

                _t.cuda.empty_cache()
    finally:
        etapa.close()
    from lib.train_panel import collect_panel_figs

    out = {
        "ok": True,
        "status": "ok",
        "stage": "04",
        "protocol": protocol,
        "folds_trained": fold_ids if protocol == PROTOCOL_CV else None,
        "models": results,
        "order": order,
        "device": str(device),
        "force": force,
        "curve_paths": [],
        "panel_figs": [],
    }
    for title, png in collect_panel_figs(out):
        if png.endswith("curvas.png"):
            out["curve_paths"].append(png)
        out["panel_figs"].append(png)
    dest = project_root() / "results" / "relatorios"
    dest.mkdir(parents=True, exist_ok=True)
    out["hw_stage"] = aggregate_stage_hardware(
        csv_paths=collect_csv_paths(out),
        dest_dir=dest,
        stage="04_cnn",
        spec=spec_from_cfg(cfg),
        title="Etapa 04 — CNNs · máquina no treino",
    )
    if not (out["hw_stage"] or {}).get("ok"):
        print(
            "[04] sem system_health.csv — folds reutilizados de uma corrida sem logger. "
            "Rode com extra_epochs=1 ou force=True para amostrar a máquina."
        )
    (dest / "cnn_train_summary.json").write_text(
        json.dumps({k: v for k, v in out.items() if k != "models"}, indent=2, default=str)
        , encoding="utf-8"
    )
    _print_cnn_report(out)
    return out
