"""Agregadores no embedding congelado. A seleção olha só a perda da validação interna."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from lib.artigo.features import FeatureStore, prepare_bag
from lib.artigo.io import commit_new, write_json_once
from lib.artigo.protocol import (
    CLASS_NAMES,
    ProtocolError,
    assert_disjoint_patients,
    assert_history_columns,
    assert_no_test_keys,
    round_half_up,
    safe_log,
)
from lib.artigo.splits import labels_of

N_CLASSES = len(CLASS_NAMES)


def set_seed(seed: int) -> None:
    seed = int(seed) % (2**32)
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_seeds(split_seed: int, n: int, purpose: str) -> list[int]:
    purpose_id = {"hp": 1, "refit": 2}[purpose]
    sequence = np.random.SeedSequence([int(split_seed), purpose_id])
    return [int(child.generate_state(1)[0]) for child in sequence.spawn(int(n))]


def bag_seed(seed: int, epoch: int, token: str) -> int:
    raw = hashlib.sha256(f"{seed}|{epoch}|{token}".encode("utf-8")).hexdigest()
    return int(raw[:8], 16)


def class_weights(labels: Iterable[int], n_classes: int = N_CLASSES) -> np.ndarray:
    counts = np.bincount(np.asarray(list(labels), dtype=np.int64), minlength=int(n_classes)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    return counts.sum() / (n_classes * counts)


def tiles_for_step(
    embeddings: np.ndarray,
    *,
    train: bool,
    max_tiles: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if (not train) or max_tiles is None or embeddings.shape[0] <= int(max_tiles):
        return embeddings
    chosen = np.sort(rng.choice(embeddings.shape[0], size=int(max_tiles), replace=False))
    return embeddings[chosen]


def prepared_cache(store: FeatureStore, patient_ids: Iterable[str], *, l2: bool) -> dict[str, np.ndarray]:
    return {str(pid): prepare_bag(store.load(pid), l2=l2) for pid in patient_ids}


class EarlyStop:
    def __init__(self, *, patience: int, min_delta: float, min_epochs: int):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.min_epochs = int(min_epochs)
        self.best = math.inf
        self.best_epoch = 0
        self.bad = 0
        self.best_state = None

    def update(self, epoch: int, val: float, state: dict) -> bool:
        if float(val) < self.best - self.min_delta:
            self.best = float(val)
            self.best_epoch = int(epoch)
            self.bad = 0
            self.best_state = state
        else:
            self.bad += 1
        return int(epoch) >= self.min_epochs and self.bad >= self.patience


class MeanPoolMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(dim), int(hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(n_classes)),
        )

    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        return self.net(tiles.mean(dim=0))


class GatedABMIL(nn.Module):
    """Atenção gated de Ilse et al. (2018). Uma bolsa de uma vez."""

    def __init__(self, dim: int, attn_dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.drop_in = nn.Dropout(float(dropout))
        self.V = nn.Linear(int(dim), int(attn_dim))
        self.U = nn.Linear(int(dim), int(attn_dim))
        self.w = nn.Linear(int(attn_dim), 1)
        self.drop_out = nn.Dropout(float(dropout))
        self.fc = nn.Linear(int(dim), int(n_classes))

    def forward(self, tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.drop_in(tiles)
        scores = self.w(torch.tanh(self.V(hidden)) * torch.sigmoid(self.U(hidden)))
        attention = torch.softmax(scores, dim=0)
        bag = (attention * hidden).sum(dim=0)
        return self.fc(self.drop_out(bag)), attention.squeeze(-1)


def _logits(model: nn.Module, tiles: torch.Tensor) -> torch.Tensor:
    out = model(tiles)
    if isinstance(out, tuple):
        return out[0]
    return out


def _adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, nodecay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith("bias"):
            nodecay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr))


def _patient_loss(model, embeddings, label: int, device, weight: float | None) -> torch.Tensor:
    logits = _logits(model, torch.from_numpy(embeddings).to(device))
    target = torch.tensor([int(label)], device=device)
    loss = F.cross_entropy(logits.view(1, -1), target)
    if weight is not None:
        loss = loss * float(weight)
    return loss


def evaluate_loss(model, cache, patient_ids, labels, device, trace) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for pid in patient_ids:
            if trace is not None:
                trace.append(("eval", int(cache[pid].shape[0]), pid))
            loss = _patient_loss(model, cache[pid], labels[pid], device, None)
            total += float(loss.detach().cpu())
            n += 1
    if n == 0:
        raise ProtocolError("validação interna vazia")
    return total / n


def train_bag_model(
    *,
    build_model: Callable[[], nn.Module],
    cache: dict[str, np.ndarray],
    train_ids: list[str],
    val_ids: list[str] | None,
    labels: dict[str, int],
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    max_tiles: int | None,
    patience: int | None,
    min_delta: float,
    min_epochs: int,
    accum_patients: int,
    device: torch.device,
    trace: list | None = None,
) -> dict[str, Any]:
    assert_disjoint_patients(train_ids, val_ids or [], where="treino do agregador")
    set_seed(seed)
    model = build_model().to(device)
    opt = _adamw(model, lr, weight_decay)
    weights = class_weights([labels[pid] for pid in train_ids])
    stopper = None
    if patience is not None:
        if not val_ids:
            raise ProtocolError("parada antecipada sem validação interna")
        stopper = EarlyStop(patience=patience, min_delta=min_delta, min_epochs=min_epochs)
    history = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = list(train_ids)
        np.random.default_rng(bag_seed(seed, epoch, "ordem")).shuffle(order)
        opt.zero_grad(set_to_none=True)
        window: list[torch.Tensor] = []
        running = 0.0
        for pid in order:
            step_rng = np.random.default_rng(bag_seed(seed, epoch, pid))
            bag = tiles_for_step(cache[pid], train=True, max_tiles=max_tiles, rng=step_rng)
            if trace is not None:
                trace.append(("train", int(bag.shape[0]), pid))
            loss = _patient_loss(model, bag, labels[pid], device, float(weights[labels[pid]]))
            window.append(loss)
            running += float(loss.detach().cpu())
            if len(window) == int(accum_patients):
                torch.stack(window).mean().backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                window = []
        if window:
            torch.stack(window).mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        train_loss = running / max(len(order), 1)
        val_loss = float("nan")
        if val_ids:
            val_loss = evaluate_loss(model, cache, val_ids, labels, device, trace)
            safe_log(f"epoca {epoch} perda_treino {train_loss:.6f} perda_val {val_loss:.6f}")
        else:
            safe_log(f"epoca {epoch} perda_treino {train_loss:.6f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if stopper is not None:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if stopper.update(epoch, val_loss, state):
                break
    if stopper is not None:
        if stopper.best_state is None:
            raise ProtocolError("nenhuma época ficou com perda de validação")
        model.load_state_dict(stopper.best_state)
        best_epoch = int(stopper.best_epoch)
        best_val = float(stopper.best)
    else:
        best_epoch = int(epochs)
        best_val = float(history[-1]["train_loss"])
    assert_history_columns(history[0].keys())
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_patients": sorted(map(str, train_ids)),
    }


def predict_proba(model, cache, patient_ids, device) -> np.ndarray:
    model.to(device)
    model.eval()
    rows = []
    with torch.no_grad():
        for pid in patient_ids:
            logits = _logits(model, torch.from_numpy(np.asarray(cache[pid])).to(device))
            rows.append(torch.softmax(logits.view(-1), dim=0).cpu().numpy())
    return np.stack(rows, axis=0)


def _device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _builder(family: str, dim: int, hp: dict[str, Any]) -> Callable[[], nn.Module]:
    if family == "mlp":
        return lambda: MeanPoolMLP(dim, int(hp["hidden"]), N_CLASSES, float(hp["dropout"]))
    if family == "abmil":
        return lambda: GatedABMIL(dim, int(hp["attn_dim"]), N_CLASSES, float(hp["dropout"]))
    raise ProtocolError(f"família torch desconhecida: {family}")


def _max_tiles(family: str, hp: dict[str, Any], cfg_abmil: dict[str, Any]) -> int | None:
    if family == "abmil":
        return int(cfg_abmil["max_tiles_train"])
    return None


def select_torch_hp(
    *,
    family: str,
    dim: int,
    cache,
    labels,
    inner_folds: list[dict],
    grid: list[dict],
    cfg_agg: dict,
    split_seed: int,
    device,
    trace,
) -> dict[str, Any]:
    hp_seeds = derive_seeds(split_seed, int(cfg_agg["init_seeds_hp"]), "hp")
    if len(hp_seeds) != 1:
        raise ProtocolError("a busca de hiperparâmetros usa uma semente de inicialização")
    scored = []
    for hp in grid:
        fold_losses = []
        fold_epochs = []
        for inner in inner_folds:
            trained = train_bag_model(
                build_model=_builder(family, dim, hp),
                cache=cache,
                train_ids=list(inner["train"]),
                val_ids=list(inner["val"]),
                labels=labels,
                epochs=int(cfg_agg["max_epochs"]),
                lr=float(hp["lr"]),
                weight_decay=float(hp["weight_decay"]),
                seed=hp_seeds[0],
                max_tiles=_max_tiles(family, hp, cfg_agg["abmil"]),
                patience=int(cfg_agg["patience"]),
                min_delta=float(cfg_agg["min_delta"]),
                min_epochs=int(cfg_agg["min_epochs"]),
                accum_patients=int(cfg_agg["accum_patients"]),
                device=device,
                trace=trace,
            )
            fold_losses.append(float(trained["best_val_loss"]))
            fold_epochs.append(int(trained["best_epoch"]))
        scored.append({"hp": hp, "mean_val_loss": float(np.mean(fold_losses)), "epochs": fold_epochs, "losses": fold_losses})
    winner = int(np.argmin([row["mean_val_loss"] for row in scored]))
    chosen_epoch = round_half_up(float(np.mean(scored[winner]["epochs"])))
    chosen_epoch = int(min(max(chosen_epoch, 1), int(cfg_agg["max_epochs"])))
    record = {"chosen": scored[winner]["hp"], "refit_epochs": chosen_epoch, "grid": scored}
    assert_no_test_keys(record, where="seleção torch")
    return record


def refit_torch(
    *,
    family: str,
    dim: int,
    cache,
    labels,
    train_ids,
    hp,
    epochs: int,
    cfg_agg: dict,
    split_seed: int,
    device,
    trace,
) -> list[dict[str, Any]]:
    models = []
    for seed in derive_seeds(split_seed, int(cfg_agg["init_seeds_refit"]), "refit"):
        trained = train_bag_model(
            build_model=_builder(family, dim, hp),
            cache=cache,
            train_ids=list(train_ids),
            val_ids=None,
            labels=labels,
            epochs=int(epochs),
            lr=float(hp["lr"]),
            weight_decay=float(hp["weight_decay"]),
            seed=int(seed),
            max_tiles=_max_tiles(family, hp, cfg_agg["abmil"]),
            patience=None,
            min_delta=float(cfg_agg["min_delta"]),
            min_epochs=int(cfg_agg["min_epochs"]),
            accum_patients=int(cfg_agg["accum_patients"]),
            device=device,
            trace=trace,
        )
        model = _builder(family, dim, hp)()
        model.load_state_dict(trained["state_dict"])
        models.append({"seed": int(seed), "model": model, "train_patients": trained["train_patients"]})
    return models


def _align_proba(clf: LogisticRegression, matrix: np.ndarray) -> np.ndarray:
    raw = clf.predict_proba(matrix)
    full = np.zeros((len(matrix), N_CLASSES), dtype=np.float64)
    for col, cls in enumerate(clf.classes_):
        full[:, int(cls)] = raw[:, col]
    if sorted(int(c) for c in clf.classes_) != list(range(N_CLASSES)):
        raise ProtocolError("a regressão logística não viu as cinco classes no treino")
    return full


def _fit_logreg(x_train, y_train, C: float, seed: int):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x_train)
    if int(scaler.n_samples_seen_) != len(x_train):
        raise ProtocolError("o scaler não foi ajustado só no treino")
    weights = class_weights(y_train)
    clf = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=1000,
        class_weight={i: float(weights[i]) for i in range(N_CLASSES)},
        random_state=int(seed) % (2**32),
    )
    clf.fit(scaled, y_train)
    return scaler, clf


def _means(cache, ids) -> np.ndarray:
    return np.stack([cache[pid].mean(axis=0) for pid in ids], axis=0)


def select_logreg(cache, labels, inner_folds, grid, split_seed) -> dict[str, Any]:
    scored = []
    y_all = labels
    for hp in grid:
        losses = []
        for inner in inner_folds:
            train_ids = list(inner["train"])
            val_ids = list(inner["val"])
            assert_disjoint_patients(train_ids, val_ids, where="logreg interno")
            scaler, clf = _fit_logreg(
                _means(cache, train_ids),
                np.array([y_all[pid] for pid in train_ids]),
                float(hp["C"]),
                split_seed,
            )
            proba = _align_proba(clf, scaler.transform(_means(cache, val_ids)))
            losses.append(
                float(
                    log_loss(
                        [y_all[pid] for pid in val_ids],
                        proba,
                        labels=list(range(N_CLASSES)),
                    )
                )
            )
        scored.append({"hp": hp, "mean_val_loss": float(np.mean(losses)), "losses": losses})
    winner = int(np.argmin([row["mean_val_loss"] for row in scored]))
    record = {"chosen": scored[winner]["hp"], "refit_epochs": None, "grid": scored}
    assert_no_test_keys(record, where="seleção logreg")
    return record


def _oof_frame(model: str, seed: int, fold: int, patient_ids, labels, proba, init_seed) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "model": model,
            "split_seed": int(seed),
            "fold": int(fold),
            "init_seed": init_seed,
            "patient_id": list(patient_ids),
            "y_true": [int(labels[pid]) for pid in patient_ids],
        }
    )
    for i in range(N_CLASSES):
        frame[f"p{i}"] = proba[:, i]
    return frame


def _write_fold_csv(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        raise ProtocolError(f"recusa sobrescrever {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    commit_new(tmp, path)


def run_aggregator(
    *,
    cfg: dict,
    family: str,
    extractor: str,
    store: FeatureStore,
    patients: pd.DataFrame,
    splits: dict,
    out_dir: Path,
    grid: list[dict] | None = None,
    trace: list | None = None,
    init_seeds_refit: int | None = None,
    max_epochs: int | None = None,
    fixed: dict | None = None,
) -> Path:
    """Treina um agregador em todas as repetições e grava o OOF, sem calcular F1."""
    if family not in {"logreg", "mlp", "abmil"}:
        raise ProtocolError(f"agregador desconhecido: {family}")
    model_name = f"{extractor}_{family}"
    labels = labels_of(patients)
    agg = dict(cfg["aggregators"])
    if max_epochs is not None:
        agg["max_epochs"] = int(max_epochs)
    if init_seeds_refit is not None:
        agg["init_seeds_refit"] = int(init_seeds_refit)
    if grid is None:
        from lib.artigo.protocol import abmil_grid, logreg_grid, mlp_grid

        grid = {"logreg": logreg_grid, "mlp": mlp_grid, "abmil": abmil_grid}[family](cfg)
    device = _device()
    l2 = bool(agg["l2_normalize_tiles"])
    out_dir = Path(out_dir)
    written = []
    for rep in splits["repetitions"]:
        for fold in rep["folds"]:
            dest = out_dir / model_name / f"seed{rep['seed']}_fold{fold['fold']}.csv"
            if dest.exists():
                existing = pd.read_csv(dest)
                got = set(existing["patient_id"].astype(str))
                if got != set(map(str, fold["test"])):
                    raise ProtocolError(f"OOF já gravado com outros pacientes: {dest}")
                continue
            ids = list(fold["train"]) + list(fold["test"])
            cache = prepared_cache(store, ids, l2=l2)
            dim = int(next(iter(cache.values())).shape[1])
            locked = None if fixed is None else fixed[f"{int(rep['seed'])}:{int(fold['fold'])}"]
            if family == "logreg":
                if locked is None:
                    selected = select_logreg(cache, labels, fold["inner"], grid, int(rep["seed"]))
                else:
                    selected = {"chosen": locked["hp"], "grid": [], "reused_primary": True}
                train_ids = list(fold["train"])
                scaler, clf = _fit_logreg(
                    _means(cache, train_ids),
                    np.array([labels[pid] for pid in train_ids]),
                    float(selected["chosen"]["C"]),
                    int(rep["seed"]),
                )
                proba = _align_proba(clf, scaler.transform(_means(cache, fold["test"])))
                frame = _oof_frame(model_name, rep["seed"], fold["fold"], fold["test"], labels, proba, "convex")
                record = {
                    "model": model_name,
                    "seed": int(rep["seed"]),
                    "fold": int(fold["fold"]),
                    "hp": selected["chosen"],
                    "grid": selected["grid"],
                    "scaler_n_samples": int(scaler.n_samples_seen_),
                    "train_patients": sorted(map(str, train_ids)),
                    "heldout_patients": sorted(map(str, fold["test"])),
                }
            else:
                if locked is None:
                    selected = select_torch_hp(
                        family=family,
                        dim=dim,
                        cache=cache,
                        labels=labels,
                        inner_folds=fold["inner"],
                        grid=grid,
                        cfg_agg=agg,
                        split_seed=int(rep["seed"]),
                        device=device,
                        trace=trace,
                    )
                else:
                    selected = {
                        "chosen": locked["hp"],
                        "refit_epochs": int(locked["refit_epochs"]),
                        "grid": [],
                        "reused_primary": True,
                    }
                fitted = refit_torch(
                    family=family,
                    dim=dim,
                    cache=cache,
                    labels=labels,
                    train_ids=list(fold["train"]),
                    hp=selected["chosen"],
                    epochs=int(selected["refit_epochs"]),
                    cfg_agg=agg,
                    split_seed=int(rep["seed"]),
                    device=device,
                    trace=trace,
                )
                probas = [predict_proba(item["model"], cache, fold["test"], device) for item in fitted]
                proba = np.mean(np.stack(probas, axis=0), axis=0)
                frame = _oof_frame(model_name, rep["seed"], fold["fold"], fold["test"], labels, proba, "mean")
                inits = pd.concat(
                    [
                        _oof_frame(model_name, rep["seed"], fold["fold"], fold["test"], labels, one, item["seed"])
                        for item, one in zip(fitted, probas)
                    ],
                    ignore_index=True,
                )
                _write_fold_csv(dest.with_name(dest.stem + "_inits.csv"), inits)
                for item in fitted:
                    ckpt = dest.parent / "checkpoints" / f"{dest.stem}_init{item['seed']}.pt"
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    tmp = ckpt.with_suffix(".pt.tmp")
                    torch.save(
                        {
                            "state_dict": item["model"].state_dict(),
                            "hp": selected["chosen"],
                            "train_patients": item["train_patients"],
                            "family": family,
                            "dim": dim,
                        },
                        tmp,
                    )
                    commit_new(tmp, ckpt)
                record = {
                    "model": model_name,
                    "seed": int(rep["seed"]),
                    "fold": int(fold["fold"]),
                    "hp": selected["chosen"],
                    "refit_epochs": int(selected["refit_epochs"]),
                    "grid": selected["grid"],
                    "train_patients": sorted(map(str, fold["train"])),
                    "heldout_patients": sorted(map(str, fold["test"])),
                }
            assert_disjoint_patients(record["train_patients"], record["heldout_patients"], where=model_name)
            assert_no_test_keys(record, where=model_name)
            write_json_once(dest.with_suffix(".selection.json"), record)
            _write_fold_csv(dest, frame)
            written.append(str(dest))
    return out_dir / model_name
