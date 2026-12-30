"""Loop de treino partilhado: AMP, acumulação, resume, ckpt por época."""

from __future__ import annotations

from lib.common import progress

import hashlib
import json
import math
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.hw_monitor import TrainingHwMonitor, attach_hw_to_result
from lib.metrics import accuracy, balanced_accuracy, macro_f1
from lib.train_panel import HISTORY_KEYS, export_train_panel

Cfg = dict[str, Any]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_class_weights(labels, num_classes: int, power: float = 1.0) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=int(num_classes)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (counts.sum() / (len(counts) * counts)) ** float(power)
    return torch.tensor(w, dtype=torch.float32)


def patient_prior(labels, num_classes: int) -> torch.Tensor:
    """Frequência de pacientes por classe, com suavização de Laplace."""
    counts = np.bincount(np.asarray(list(labels), dtype=np.int64), minlength=int(num_classes)).astype(np.float64)
    counts = counts + 1.0
    return torch.tensor(counts / counts.sum(), dtype=torch.float32)


class LogitAdjustLoss(nn.Module):
    """CE em logits + tau * log(prior). O softmax gravado no CSV continua cru.

    O prior é o de pacientes do fold de treino. Somar o ajuste de novo na
    inferência distorceria o voto mole; a calibração de decisão fica na agregação.
    """

    def __init__(self, prior: torch.Tensor, tau: float = 1.0):
        super().__init__()
        p = prior.detach().float().clamp_min(1e-8)
        p = p / p.sum()
        self.register_buffer("log_prior", torch.log(p))
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prior = self.log_prior.to(device=logits.device, dtype=torch.float32)
        adjusted = logits.float() + self.tau * log_prior.unsqueeze(0)
        return F.cross_entropy(adjusted, target)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        pt = torch.exp(-ce).clamp(min=1e-8, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_criterion(
    *,
    loss: str,
    patient_labels,
    num_classes: int,
    tau: float = 1.0,
    gamma: float = 2.0,
    use_class_weights: bool = False,
    tile_labels=None,
    class_weight_power: float = 1.0,
    device: torch.device,
) -> nn.Module:
    """logit_adjust e focal ignoram o peso da CE para não corrigir o desbalanceamento duas vezes."""
    name = str(loss or "ce").strip().lower()
    if name == "logit_adjust":
        prior = patient_prior(patient_labels, num_classes).to(device)
        return LogitAdjustLoss(prior, tau=float(tau))
    if name == "focal":
        return FocalLoss(gamma=float(gamma))
    if use_class_weights and tile_labels is not None and len(list(tile_labels)):
        weight = compute_class_weights(tile_labels, num_classes, class_weight_power).to(device)
        return nn.CrossEntropyLoss(weight=weight)
    return nn.CrossEntropyLoss()


class WarmupCosine:
    """Warmup linear seguido de um cosseno, sem reinício.

    step() é chamado uma vez no fim de cada época e não recebe o número da
    época: passar o índice absoluto desalinha este scheduler. A classe fica
    no topo do módulo para ser serializável.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        start_factor: float = 0.01,
        eta_min: float = 0.0,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.total_epochs = max(int(total_epochs), 1)
        self.start_factor = float(start_factor)
        self.eta_min = float(eta_min)
        self.last_epoch = 0
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self._apply(0)

    def _lrs_for(self, completed: int) -> list[float]:
        warm = self.warmup_epochs
        if warm > 0 and int(completed) < warm:
            alpha = float(completed) / float(warm)
            factor = self.start_factor + (1.0 - self.start_factor) * alpha
            return [base * factor for base in self.base_lrs]
        t = int(completed) - warm
        tmax = max(1, self.total_epochs - warm)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0), tmax) / tmax))
        return [self.eta_min + (base - self.eta_min) * cosine for base in self.base_lrs]

    def _apply(self, completed: int) -> None:
        for group, lr in zip(self.optimizer.param_groups, self._lrs_for(completed)):
            group["lr"] = float(lr)

    def step(self, epoch: Optional[int] = None) -> None:
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = int(epoch)
        self._apply(self.last_epoch)

    def state_dict(self) -> dict[str, Any]:
        return {"last_epoch": int(self.last_epoch), "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.last_epoch = int(state.get("last_epoch") or 0)
        saved = state.get("base_lrs") or []
        if saved and len(saved) == len(self.base_lrs):
            self.base_lrs = [float(v) for v in saved]
        self._apply(self.last_epoch)


def train_fingerprint(cfg: Cfg, section: str) -> str:
    """Identifica a receita de treino. Um last.pt de outra receita não é retomado."""
    sec = cfg.get(section) or {}
    aug = cfg.get("augment") or {}
    tumor = cfg.get("tumor") or {}
    agg = cfg.get("aggregate") or {}
    override = tumor.get("threshold_override")
    payload = {
        "v": 1,
        "section": str(section),
        "loss": str(sec.get("loss") or "ce"),
        "tau": float(sec.get("logit_adjust_tau") or 1.0),
        "focal_gamma": float(sec.get("focal_gamma") or 2.0),
        "sampler": bool(sec.get("use_weighted_sampler", False)),
        "class_weights": bool(sec.get("use_class_weights", False)),
        "scheduler": str(sec.get("scheduler") or "cosine"),
        "warmup": int(sec.get("warmup_epochs") or 0),
        "soup_k": int(sec.get("soup_k") or 1),
        "smooth": int(sec.get("checkpoint_smooth_window") or 1),
        "min_epoch": int(sec.get("checkpoint_min_epoch") or 1),
        "pool": str(sec.get("pool") or "cls"),
        "dropout": float(sec.get("dropout") or 0.0),
        "weight_decay": float(sec.get("weight_decay") or 0.0),
        "background_p": float(aug.get("background_p") or 0.0),
        "threshold": None if override is None else float(override),
        "aggregate": str(agg.get("method") or "soft_vote"),
        "top_k": float(agg.get("top_k_percent") or 0.30),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _smooth_scores(
    history: dict,
    window: int,
    min_epoch: int,
    score_key: str = "val_f1_patient",
) -> list[tuple[int, float]]:
    """Média móvel cheia. A primeira janela de 3, com mínimo na época 3, sai na época 5."""
    epochs = [int(v) for v in (history.get("epoch") or [])]
    scores = [float(v) for v in (history.get(score_key) or [])]
    eligible = [(ep, sc) for ep, sc in zip(epochs, scores) if ep >= int(min_epoch)]
    width = max(1, int(window))
    if len(eligible) < width:
        return []
    out = []
    for i in range(width - 1, len(eligible)):
        chunk = eligible[i + 1 - width : i + 1]
        out.append((chunk[-1][0], float(sum(sc for _, sc in chunk) / width)))
    return out


def _top_soup_epochs(
    history: dict,
    window: int,
    min_epoch: int,
    soup_k: int,
    score_key: str = "val_f1_patient",
) -> list[int]:
    ranked = sorted(
        _smooth_scores(history, window, min_epoch, score_key),
        key=lambda item: item[1],
        reverse=True,
    )
    chosen: list[int] = []
    for ep, _score in ranked:
        if ep not in chosen:
            chosen.append(ep)
        if len(chosen) >= max(1, int(soup_k)):
            break
    return chosen


def _average_state_dicts(paths: list[Path]) -> dict[str, torch.Tensor]:
    """Média em CPU, um checkpoint de cada vez. Inteiros (contagens) ficam do primeiro."""
    acc: dict[str, torch.Tensor] = {}
    frozen: dict[str, torch.Tensor] = {}
    n = 0
    for path in paths:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        if not acc:
            for key, value in state.items():
                if torch.is_floating_point(value):
                    acc[key] = value.detach().float().clone()
                else:
                    frozen[key] = value.detach().clone()
        else:
            for key, value in state.items():
                if key in acc and torch.is_floating_point(value):
                    acc[key] += value.detach().float()
        n += 1
        del blob, state
    if n == 0:
        raise RuntimeError("soup sem checkpoints.")
    for key in acc:
        acc[key] /= float(n)
    acc.update(frozen)
    return acc


def amp_ctx(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    try:
        from torch.amp import autocast

        return autocast("cuda", enabled=True)
    except Exception:
        from torch.cuda.amp import autocast

        return autocast(enabled=True)


def make_scaler(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return None
    try:
        from torch.amp import GradScaler

        return GradScaler("cuda")
    except Exception:
        from torch.cuda.amp import GradScaler

        return GradScaler()


OOF_PRED_NAME = "predicoes_tile_oof.csv"


def consolidate_oof_predictions(model_dir: Path, folds, *, dest_name: str = OOF_PRED_NAME) -> dict[str, Any]:
    """Concatena as predições de teste de cada fold numa estimativa out-of-fold.

    Cada paciente é teste em exatamente um fold (garantido na etapa 02), então
    a concatenação prediz cada paciente uma única vez, com um modelo que nunca
    o viu. É esse CSV que as etapas 06, 07 e 08 consomem no protocolo de
    validação cruzada — o `predicoes_tile_test.csv` de um fold isolado cobre
    apenas 1/5 da coorte e não deve ser usado sozinho.
    """
    model_dir = Path(model_dir)
    frames = []
    missing = []
    for k in folds:
        p = model_dir / f"fold{int(k)}" / "predicoes_tile_test.csv"
        if not p.is_file():
            missing.append(int(k))
            continue
        df = pd.read_csv(p)
        df["fold"] = int(k)
        frames.append(df)
    if missing:
        raise FileNotFoundError(
            f"{model_dir.name}: faltam predições dos folds {missing}. "
            "Rode a etapa de treino para esses folds antes de consolidar o OOF."
        )
    oof = pd.concat(frames, ignore_index=True)
    per_patient = oof.groupby("patient_id")["fold"].nunique()
    repeated = sorted(per_patient[per_patient > 1].index.astype(str).tolist())
    if repeated:
        raise ValueError(
            f"{model_dir.name}: pacientes preditos em mais de um fold: {repeated[:8]}. "
            "O folds.csv não é uma partição — re-rode a etapa 02."
        )
    dest = model_dir / dest_name
    oof.to_csv(dest, index=False, encoding="utf-8-sig")
    return {
        "oof_path": str(dest),
        "oof_n_tiles": int(len(oof)),
        "oof_n_patients": int(oof["patient_id"].nunique()),
        "oof_n_folds": int(oof["fold"].nunique()),
        "oof_f1_tile": macro_f1(oof["y_true"], oof["y_pred"], int(oof["y_true"].max()) + 1),
        "oof_acc_tile": accuracy(oof["y_true"], oof["y_pred"]),
    }


def channels_last_enabled(cfg: Cfg, section: str = "cnn") -> bool:
    """Lê `profiles.*.torch.channels_last`. Só vale para as CNNs.

    O perfil com Tensor Cores (RTX 4050 / RTX 5060) liga a flag; a GTX 1080
    (Pascal) mantém false. Em ViT (Phikon / UNI v1) o ganho é nulo, então o
    probe fica de fora mesmo com a flag ligada.
    """
    if str(section) != "cnn":
        return False
    tcfg = ((cfg.get("hardware") or {}).get("torch")) or {}
    return bool(tcfg.get("channels_last", False))


def ckpt_paths(out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    return {
        "dir": out_dir,
        "last": out_dir / "last.pt",
        "best": out_dir / "best.pt",
        "hist": out_dir / "history.json",
        "summary": out_dir / "train_summary.json",
        "pred": out_dir / "predicoes_tile_test.csv",
        "pred_val": out_dir / "predicoes_tile_val.csv",
        "epochs": out_dir / "epochs",
        "soup": out_dir / "soup.pt",
        "best_single": out_dir / "best_single.pt",
    }


def empty_history() -> dict[str, list]:
    return {k: [] for k in HISTORY_KEYS}


def _sync_history(history: dict | None) -> dict[str, list]:
    """Garante as chaves novas se o last.pt veio de um treino antigo."""
    out = empty_history()
    src = history or {}
    for k in HISTORY_KEYS:
        if k in src and isinstance(src[k], list):
            out[k] = list(src[k])
    n = max((len(out[k]) for k in HISTORY_KEYS if k != "epoch"), default=0)
    if n and len(out["epoch"]) < n:
        out["epoch"] = list(range(1, n + 1))
    return out


def read_last_epoch(last_path: Path) -> int:
    if not last_path.is_file():
        return 0
    try:
        blob = torch.load(last_path, map_location="cpu", weights_only=False)
    except Exception:
        return 0
    if isinstance(blob, dict):
        return int(blob.get("epoch") or 0)
    return 0


def is_training_complete(out_dir: Path, target_epochs: int, fingerprint: Optional[str] = None) -> bool:
    p = ckpt_paths(out_dir)
    if not (p["last"].is_file() and p["best"].is_file() and p["pred"].is_file()):
        return False
    if read_last_epoch(p["last"]) < int(target_epochs):
        return False
    if not fingerprint:
        return True
    try:
        blob = torch.load(p["last"], map_location="cpu", weights_only=False)
    except Exception:
        return False
    prev = blob.get("fingerprint") if isinstance(blob, dict) else None
    return prev == fingerprint


def assert_resume_allowed(out_dir: Path, fingerprint: Optional[str], force: bool) -> None:
    """Recusa retomar um last.pt de outra loss, cabeça, sampler ou limiar."""
    if force or not fingerprint:
        return
    last = ckpt_paths(out_dir)["last"]
    if not last.is_file():
        return
    try:
        blob = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"{out_dir}: last.pt ilegível ({exc}). Passe force=True para recomeçar."
        ) from exc
    prev = blob.get("fingerprint") if isinstance(blob, dict) else None
    if prev != fingerprint:
        raise RuntimeError(
            f"{out_dir}: checkpoint incompatível com a config atual "
            f"(gravado={prev!r}, atual={fingerprint}). "
            "Passe force=True para recomeçar. Os pesos atuais só são substituídos nesse caso."
        )


def load_train_summary(out_dir: Path) -> dict[str, Any]:
    p = ckpt_paths(out_dir)
    if p["summary"].is_file():
        try:
            blob = json.loads(p["summary"].read_text(encoding="utf-8"))
            return attach_hw_to_result(blob, out_dir)
        except Exception:
            pass
    hist = {}
    if p["hist"].is_file():
        try:
            hist = json.loads(p["hist"].read_text(encoding="utf-8"))
        except Exception:
            hist = {}
    summary = {
        "ok": True,
        "status": "reused",
        "best_path": str(p["best"]) if p["best"].is_file() else None,
        "last_path": str(p["last"]) if p["last"].is_file() else None,
        "pred_csv": str(p["pred"]) if p["pred"].is_file() else None,
        "history": hist,
        "epochs_ran": read_last_epoch(p["last"]),
        "reused": True,
        "curve_path": str(p["dir"] / "curvas.png") if (p["dir"] / "curvas.png").is_file() else None,
        "panel_figs": [str(x) for x in sorted((p["dir"] / "figuras").glob("*.png"))]
        if (p["dir"] / "figuras").is_dir()
        else [],
    }
    return attach_hw_to_result(summary, out_dir)


@torch.no_grad()
def eval_loader(
    model,
    loader,
    device,
    *,
    n_classes: int,
    desc: str,
    channels_last: bool = False,
    criterion=None,
) -> dict[str, Any]:
    model.eval()
    ys, ps, paths, pats, probs = [], [], [], [], []
    loss_sum = 0.0
    n_seen = 0
    for xb, y, path, patient in progress(loader, desc=desc, leave=False):
        xb = xb.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        if channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        logits = model(xb)
        if criterion is not None:
            loss_sum += float(criterion(logits.float(), y_dev).detach().cpu()) * int(y.shape[0])
            n_seen += int(y.shape[0])
        pr = torch.softmax(logits, dim=1)
        pred = pr.argmax(dim=1)
        ys.extend(y.numpy().tolist())
        ps.extend(pred.cpu().numpy().tolist())
        paths.extend(list(path))
        pats.extend(list(patient))
        probs.append(pr.cpu().numpy())
    y_true = np.asarray(ys, dtype=int)
    y_pred = np.asarray(ps, dtype=int)
    y_prob = np.concatenate(probs, axis=0) if probs else np.zeros((0, n_classes), dtype=np.float32)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "paths": paths,
        "patients": pats,
        "acc": accuracy(y_true, y_pred),
        "f1": macro_f1(y_true, y_pred, n_classes),
        "balanced_acc": balanced_accuracy(y_true, y_pred, n_classes),
        "loss": (loss_sum / max(n_seen, 1)) if criterion is not None else None,
    }


def save_pred_csv(pred: dict[str, Any], path: Path, n_classes: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        "path": pred["paths"],
        "patient_id": pred["patients"],
        "y_true": pred["y_true"],
        "y_pred": pred["y_pred"],
    }
    yp = pred["y_prob"]
    for c in range(n_classes):
        rows[f"y_prob_{c}"] = yp[:, c] if yp.size else []
    frame = pd.DataFrame(rows)
    from lib.aggregate import attach_p_tumor

    frame = attach_p_tumor(frame)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def patient_metrics_from_eval(pred: dict[str, Any], n_classes: int, cfg: Optional[Cfg] = None) -> dict[str, Any]:
    empty = {
        "f1": 0.0,
        "acc": 0.0,
        "balanced_acc": 0.0,
        "n": 0,
        "y_true": np.zeros((0,), dtype=int),
        "y_pred": np.zeros((0,), dtype=int),
        "patients": [],
    }
    if not pred.get("patients"):
        return empty
    from lib.aggregate import aggregate_patients, attach_p_tumor

    df = pd.DataFrame(
        {
            "path": pred["paths"],
            "patient_id": pred["patients"],
            "y_true": pred["y_true"],
            "y_pred": pred["y_pred"],
        }
    )
    yp = pred["y_prob"]
    for c in range(n_classes):
        df[f"y_prob_{c}"] = yp[:, c] if yp.size else []
    df = attach_p_tumor(df)
    agg = aggregate_patients(df, n_classes, cfg)
    yt = agg["y_true"].to_numpy(dtype=int)
    yp_hat = agg["y_pred_soft"].to_numpy(dtype=int)
    return {
        "f1": macro_f1(yt, yp_hat, n_classes),
        "acc": accuracy(yt, yp_hat),
        "balanced_acc": balanced_accuracy(yt, yp_hat, n_classes),
        "n": int(len(agg)),
        "y_true": yt,
        "y_pred": yp_hat,
        "patients": agg["patient_id"].astype(str).tolist(),
    }


def patient_f1_from_eval(pred: dict[str, Any], n_classes: int) -> float:
    return float(patient_metrics_from_eval(pred, n_classes)["f1"])


def save_history_plot(history: dict, out_path: Path, title: str, *, best_epoch: Optional[int] = None) -> Optional[Path]:
    from lib.train_panel import plot_overlay_compact

    return plot_overlay_compact(history, Path(out_path), title, best_epoch=best_epoch)


def _save_epoch_files(
    paths: dict[str, Path],
    *,
    model: nn.Module,
    optimizer,
    scaler,
    epoch: int,
    best_f1: float,
    best_epoch: int,
    history: dict,
    model_key: str,
    extra: Optional[dict] = None,
    scheduler=None,
    fingerprint: Optional[str] = None,
) -> None:
    paths["dir"].mkdir(parents=True, exist_ok=True)
    paths["epochs"].mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "history": history,
        "key": model_key,
    }
    if scaler is not None and hasattr(scaler, "state_dict"):
        payload["scaler"] = scaler.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler"] = scheduler.state_dict()
    if fingerprint:
        payload["fingerprint"] = str(fingerprint)
    if extra:
        payload.update(extra)
    torch.save(payload, paths["last"])
    # pesos da época (sem optimizer) — retomar/inspecionar sem duplicar 300 MB
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": int(epoch),
            "best_f1": float(best_f1),
            "best_epoch": int(best_epoch),
            "key": model_key,
            "val_f1": (history.get("val_f1") or [None])[-1],
        },
        paths["epochs"] / f"epoch_{int(epoch):03d}.pt",
    )
    paths["hist"].write_text(json.dumps(history, indent=2), encoding="utf-8")


def fit(
    model: nn.Module,
    *,
    cfg: Cfg,
    train_loader,
    val_loader,
    test_loader,
    out_dir: Path,
    device: torch.device,
    model_key: str,
    epochs: int,
    optimizer,
    scheduler,
    criterion,
    n_classes: int,
    accumulate: int = 1,
    force: bool = False,
    resume: bool = True,
    before_train_step: Optional[Callable[[nn.Module], None]] = None,
    checkpoint_metric: str = "val_f1_tile",
    run_test: bool = True,
    section: str = "cnn",
    fingerprint: Optional[str] = None,
) -> dict[str, Any]:
    """Treina até `epochs`. Se last.pt já tem N≥epochs e há preds, reusa.

    Para treinar mais épocas depois: suba `cnn.epochs` / `phikon.epochs` /
    `uni.epochs` no YAML ou passe `epochs=` maior — o loop continua a partir
    de last.pt (não zera). `force=True` recomeça do ImageNet/cabeça nova.
    """
    paths = ckpt_paths(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_resume_allowed(out_dir, fingerprint, force)
    target = int(epochs)
    accum = max(1, int(accumulate))
    data = cfg.get("data") or {}
    amp_on = bool(data.get("amp", True))
    scaler = make_scaler(device, amp_on)
    use_cl = channels_last_enabled(cfg, section) and device.type == "cuda"
    if use_cl:
        model = model.to(memory_format=torch.channels_last)

    start_ep = 1
    best_f1 = -1.0
    best_ep = 0
    history = empty_history()

    if (not force) and resume and paths["last"].is_file():
        blob = torch.load(paths["last"], map_location=device, weights_only=False)
        model.load_state_dict(blob["model"], strict=False)
        try:
            optimizer.load_state_dict(blob["optimizer"])
        except Exception as exc:
            print(f"[{model_key}] optimizer do last.pt não carregou ({exc}); segue com AdamW novo.")
        if scaler is not None and blob.get("scaler"):
            try:
                scaler.load_state_dict(blob["scaler"])
            except Exception:
                pass
        if scheduler is not None and blob.get("scheduler") and hasattr(scheduler, "load_state_dict"):
            try:
                scheduler.load_state_dict(blob["scheduler"])
            except Exception as exc:
                print(f"[{model_key}] scheduler do last.pt não carregou ({exc}); segue do início do cosseno.")
        start_ep = int(blob.get("epoch", 0)) + 1
        best_f1 = float(blob.get("best_f1", -1.0))
        best_ep = int(blob.get("best_epoch", 0))
        history = _sync_history(blob.get("history") or history)
        print(f"[{model_key}] resume last.pt época {start_ep - 1} → alvo {target}")

    if (not force) and start_ep > target and paths["pred"].is_file():
        print(f"[{model_key}] já treinado até época {start_ep - 1} (>= {target}). Reusando.")
        summary = load_train_summary(out_dir)
        summary["status"] = "reused"
        summary["reused"] = True
        summary["ok"] = True
        return attach_hw_to_result(summary, out_dir)

    need_train = start_ep <= target

    sec = cfg.get(section) or {}
    score_key = "val_f1_patient" if str(checkpoint_metric) == "val_f1_patient" else "val_f1"
    smooth_window = int(sec.get("checkpoint_smooth_window") or 3)
    min_epoch = int(sec.get("checkpoint_min_epoch") or 3)
    soup_k = int(sec.get("soup_k") or 3)
    es_cfg = sec.get("early_stopping") or {}
    stopper = None
    if bool(es_cfg.get("enabled", False)):
        stopper = EpochEarlyStop(
            patience=int(es_cfg.get("patience") or 6),
            min_delta=float(es_cfg.get("min_delta") or 1e-4),
            mode="max",
        )

    n_train_steps = max(1, len(train_loader))
    epoch_range = range(start_ep, target + 1) if need_train else range(0, 0)
    hw_mon = TrainingHwMonitor(
        cfg, paths["dir"], model_key, resume=(not force) and resume and paths["last"].is_file()
    )
    with hw_mon:
        for epoch in progress(epoch_range, desc=f"{model_key} épocas", leave=True):
            hw_mon.set_context(fase="train", epoca=int(epoch), nota="")
            model.train()
            if before_train_step is not None:
                before_train_step(model)
            losses: list[float] = []
            train_ys: list[int] = []
            train_ps: list[int] = []
            optimizer.zero_grad(set_to_none=True)
            for step, (xb, y, _, _) in enumerate(
                progress(train_loader, desc=f"{model_key} train ep {epoch}", leave=False), start=1
            ):
                xb = xb.to(device, non_blocking=True)
                if use_cl:
                    xb = xb.contiguous(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)
                with amp_ctx(device, amp_on):
                    logits = model(xb)
                    loss = criterion(logits, y) / float(accum)
                train_ys.extend(y.detach().cpu().tolist())
                train_ps.extend(logits.detach().argmax(dim=1).cpu().tolist())
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                do_step = (step % accum == 0) or (step == n_train_steps)
                if do_step:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach().cpu()) * float(accum))
            if scheduler is not None:
                scheduler.step()
            lr_now = float(optimizer.param_groups[0].get("lr") or 0.0)
            hw_mon.set_context(fase="val", epoca=int(epoch))
            val = eval_loader(
                model,
                val_loader,
                device,
                n_classes=n_classes,
                desc=f"{model_key} val ep {epoch}",
                channels_last=use_cl,
                criterion=criterion,
            )
            val_pat = patient_metrics_from_eval(val, n_classes, cfg)
            history = _sync_history(history)
            history["epoch"].append(int(epoch))
            history["train_loss"].append(float(np.mean(losses) if losses else 0.0))
            history["val_loss"].append(float(val["loss"] if val.get("loss") is not None else 0.0))
            history["train_acc"].append(accuracy(train_ys, train_ps))
            history["val_acc"].append(float(val["acc"]))
            history["train_f1"].append(macro_f1(train_ys, train_ps, n_classes))
            history["val_f1"].append(float(val["f1"]))
            history["val_balanced_acc"].append(float(val["balanced_acc"]))
            history["val_f1_patient"].append(float(val_pat["f1"]))
            history["val_patient_acc"].append(float(val_pat["acc"]))
            history["val_patient_balanced_acc"].append(float(val_pat["balanced_acc"]))
            history["lr"].append(lr_now)
            smoothed = _smooth_scores(history, smooth_window, min_epoch, score_key)
            score = smoothed[-1][1] if smoothed else None
            if score is not None and score > best_f1:
                best_f1 = float(score)
                best_ep = int(epoch)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "f1": best_f1,
                        "key": model_key,
                        "metric": checkpoint_metric,
                        "fingerprint": fingerprint,
                        "smoothed": True,
                    },
                    paths["best"],
                )
            _save_epoch_files(
                paths,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_f1=best_f1,
                best_epoch=best_ep,
                history=history,
                model_key=model_key,
                scheduler=scheduler,
                fingerprint=fingerprint,
            )
            smooth_txt = f"{score:.4f}" if score is not None else "n/a"
            print(
                f"[{model_key}] ep {epoch}/{target}  loss={history['train_loss'][-1]:.4f}  "
                f"train_acc={history['train_acc'][-1]:.4f}  val_loss={history['val_loss'][-1]:.4f}  "
                f"val_acc={val['acc']:.4f}  val_bal={val['balanced_acc']:.4f}  "
                f"val_f1={val['f1']:.4f}  val_f1_pac={val_pat['f1']:.4f}  "
                f"val_acc_pac={val_pat['acc']:.4f}  smooth={smooth_txt}  best={best_f1:.4f}@{best_ep}"
            )
            hw_mon.sample(nota=f"epoch_{epoch}_end")
            if stopper is not None and stopper.step(val_pat["f1"] if str(checkpoint_metric) == "val_f1_patient" else val["f1"]):
                print(f"[{model_key}] early stopping na época {epoch}")
                break

        soup_epochs = _top_soup_epochs(history, smooth_window, min_epoch, soup_k, score_key)
        if paths["best"].is_file():
            shutil.copy2(paths["best"], paths["best_single"])
        soup_files = [paths["epochs"] / f"epoch_{int(ep):03d}.pt" for ep in soup_epochs]
        soup_files = [path for path in soup_files if path.is_file()]
        if soup_files:
            averaged = _average_state_dicts(soup_files)
            soup_blob = {
                "model": averaged,
                "soup": True,
                "soup_epochs": [int(ep) for ep in soup_epochs],
                "key": model_key,
                "fingerprint": fingerprint,
                "f1": best_f1,
                "epoch": best_ep,
            }
            torch.save(soup_blob, paths["soup"])
            torch.save(soup_blob, paths["best"])
            model.load_state_dict(averaged, strict=False)
            print(f"[{model_key}] soup de {len(soup_files)} checkpoints: épocas {soup_epochs}")
        elif paths["best"].is_file():
            blob = torch.load(paths["best"], map_location=device, weights_only=False)
            model.load_state_dict(blob["model"], strict=False)

        class_names = list(cfg.get("class_names") or [str(i) for i in range(n_classes)])
        try:
            n_train = len(train_loader.dataset)
            n_val = len(val_loader.dataset)
        except Exception:
            n_train = n_val = None

        result: dict[str, Any] = {
            "ok": True,
            "status": "ok",
            "reused": False,
            "model_key": model_key,
            "best_epoch": best_ep,
            "best_val_f1": best_f1,
            "epochs_ran": int(len(history.get("val_f1") or [])),
            "target_epochs": target,
            "best_path": str(paths["best"]),
            "last_path": str(paths["last"]),
            "history": history,
            "curve_path": None,
            "checkpoint_metric": str(checkpoint_metric),
            "checkpoint_smooth_window": smooth_window,
            "soup_epochs": [int(ep) for ep in soup_epochs],
            "fingerprint": fingerprint,
            "n_train": n_train,
            "n_val": n_val,
        }
        test = None
        test_pat = None
        if run_test and test_loader is not None:
            try:
                n_test = len(test_loader.dataset)
            except Exception:
                n_test = 1
            if n_test:
                if val_loader is not None:
                    hw_mon.set_context(fase="val_final")
                    val_final = eval_loader(
                        model,
                        val_loader,
                        device,
                        n_classes=n_classes,
                        desc=f"{model_key} val final",
                        channels_last=use_cl,
                        criterion=criterion,
                    )
                    save_pred_csv(val_final, paths["pred_val"], n_classes)
                hw_mon.set_context(fase="test")
                test = eval_loader(
                    model,
                    test_loader,
                    device,
                    n_classes=n_classes,
                    desc=f"{model_key} teste",
                    channels_last=use_cl,
                    criterion=criterion,
                )
                csv = save_pred_csv(test, paths["pred"], n_classes)
                test_pat = patient_metrics_from_eval(test, n_classes, cfg)
                result["test_f1_tile"] = test["f1"]
                result["test_acc_tile"] = test["acc"]
                result["test_balanced_acc_tile"] = test["balanced_acc"]
                result["test_f1_patient"] = test_pat["f1"]
                result["test_acc_patient"] = test_pat["acc"]
                result["test_balanced_acc_patient"] = test_pat["balanced_acc"]
                result["pred_csv"] = str(csv)
                result["n_test"] = int(len(test["y_true"]))

    run_meta = {
        "section": section,
        "metric_queen": cfg.get("metric_queen"),
        "seed": cfg.get("seed"),
        "profile": cfg.get("_profile_name"),
        "universe": (cfg.get(section) or {}).get("tiles") or (cfg.get("eval") or {}).get("universe"),
        "n_train": n_train,
        "n_val": n_val,
        "amp": amp_on,
        "epochs_target": target,
        "lr": (cfg.get(section) or {}).get("lr"),
        "weight_decay": (cfg.get(section) or {}).get("weight_decay"),
    }
    panel = export_train_panel(
        out_dir=paths["dir"],
        history=history,
        model_key=model_key,
        class_names=class_names,
        best_epoch=best_ep,
        checkpoint_metric=str(checkpoint_metric),
        test_tile=test,
        test_patient=test_pat,
        run_meta=run_meta,
        n_classes=n_classes,
    )
    result["curve_path"] = panel.get("paths", {}).get("fig_overlay") or result.get("curve_path")
    result["panel_figs"] = panel.get("figs") or []
    result["panel_dir"] = panel.get("fig_dir")
    result["panel"] = {k: v for k, v in (panel.get("summary") or {}).items()}
    if panel.get("paths"):
        result["training_history_csv"] = panel["paths"].get("training_history")
        result["metrics_test_csv"] = panel["paths"].get("metrics_test")
    attach_hw_to_result(result, paths["dir"])
    paths["summary"].write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2, default=str),
        encoding="utf-8",
    )
    return result


class EpochEarlyStop:
    def __init__(self, *, patience: int = 6, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = str(mode)
        self.best: Optional[float] = None
        self.bad = 0
        self.stopped = False

    def step(self, value: float) -> bool:
        v = float(value)
        if v != v or v in (float("inf"), float("-inf")):
            self.bad += 1
        else:
            improved = False
            if self.best is None:
                improved = True
            elif self.mode == "min":
                improved = v < self.best - self.min_delta
            else:
                improved = v > self.best + self.min_delta
            if improved:
                self.best = v
                self.bad = 0
            else:
                self.bad += 1
        if self.bad >= self.patience:
            self.stopped = True
        return self.stopped
