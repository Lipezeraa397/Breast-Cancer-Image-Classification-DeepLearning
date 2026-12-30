"""ResNet-50 ponta a ponta e a mesma rede com a cabeça só. A época sai da perda interna."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from lib.artigo.aggregators import _oof_frame, _write_fold_csv, set_seed
from lib.artigo.io import commit_new, write_json_once
from lib.artigo.protocol import (
    ProtocolError,
    assert_disjoint_patients,
    assert_history_columns,
    assert_no_test_keys,
    safe_log,
)
from lib.datasets import RandomRot90, tile_balance_weights

N_CLASSES = 5


def choose_epoch(curves: list[list[float]]) -> int:
    arr = np.asarray(curves, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ProtocolError("curvas de validação da CNN vazias")
    if np.isnan(arr).any():
        raise ProtocolError("perda de validação ausente na curva da CNN")
    return int(np.argmin(arr.mean(axis=0))) + 1


def apply_train_mode(model: nn.Module, mode: str, head_name: str = "fc") -> None:
    modules = dict(model.named_modules())
    if head_name not in modules:
        raise ProtocolError(f"a CNN não tem cabeça {head_name}")
    if mode == "finetune":
        for param in model.parameters():
            param.requires_grad = True
        return
    if mode == "frozen_head":
        for param in model.parameters():
            param.requires_grad = False
        for param in modules[head_name].parameters():
            param.requires_grad = True
        return
    raise ProtocolError(f"modo de CNN desconhecido: {mode}")


def assert_train_mode(model: nn.Module, mode: str, head_name: str = "fc") -> None:
    head_ids = {id(param) for param in dict(model.named_modules())[head_name].parameters()}
    for param in model.parameters():
        trainable = bool(param.requires_grad)
        if mode == "finetune" and not trainable:
            raise ProtocolError("fine-tune deixou parâmetro congelado")
        if mode == "frozen_head" and trainable != (id(param) in head_ids):
            raise ProtocolError("a cabeça congelada treinou o tronco ou esqueceu a cabeça")


def patient_mean_proba(proba: np.ndarray, patient_ids: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(np.asarray(proba, dtype=float))
    frame.columns = [f"p{i}" for i in range(frame.shape[1])]
    frame["patient_id"] = [str(pid) for pid in patient_ids]
    return frame.groupby("patient_id", sort=True).mean()


def micro_batch_for(cfg: dict, gpu_name: str) -> int:
    table = cfg["runtime"]["micro_batch_by_gpu"]
    for key, value in table.items():
        if key != "default" and key in str(gpu_name):
            return int(value)
    return int(table["default"])


def accumulation_steps(cfg: dict, micro: int) -> int:
    effective = int(cfg["cnn"]["effective_batch"])
    if micro <= 0 or effective % micro != 0:
        raise ProtocolError(f"batch efetivo {effective} não é múltiplo do micro-batch {micro}")
    return effective // micro


def build_resnet50(cfg: dict, *, pretrained: bool) -> nn.Module:
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    if pretrained and cfg["cnn"]["weights"] != "IMAGENET1K_V2":
        raise ProtocolError("os pesos da ResNet-50 deixaram de ser IMAGENET1K_V2")
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    return model


def _transforms(cfg: dict, *, train: bool):
    from torchvision import transforms

    spec = cfg["features"]["transform"]
    normalize = transforms.Normalize(tuple(spec["mean"]), tuple(spec["std"]))
    if not train:
        return transforms.Compose(
            [
                transforms.Resize(int(spec["resize"])),
                transforms.CenterCrop(int(spec["center_crop"])),
                transforms.ToTensor(),
                normalize,
            ]
        )
    jitter = cfg["cnn"]["color_jitter"]
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRot90(),
            transforms.ColorJitter(
                brightness=float(jitter["brightness"]),
                contrast=float(jitter["contrast"]),
                saturation=float(jitter["saturation"]),
                hue=float(jitter["hue"]),
            ),
            transforms.ToTensor(),
            normalize,
        ]
    )


class TileImages(Dataset):
    def __init__(self, frame: pd.DataFrame, transform, background=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.background = background

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        from PIL import Image

        row = self.frame.iloc[index]
        image = Image.open(row["abs_path"]).convert("RGB")
        if self.background is not None:
            image = self.background(image, src_path=str(row["tile_path"]))
        return self.transform(image), int(row["label_idx"]), str(row["patient_id"])


def epoch_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    train: bool,
    optimizer: torch.optim.Optimizer | None = None,
    accum: int = 1,
) -> float:
    model.train(train)
    total = 0.0
    seen = 0
    use_amp = train and device.type == "cuda"
    try:
        from torch.amp import GradScaler, autocast
    except ImportError:
        GradScaler = None
        autocast = None
    scaler = GradScaler("cuda") if use_amp and GradScaler is not None else None
    if train:
        if optimizer is None:
            raise ProtocolError("treino da CNN sem otimizador")
        optimizer.zero_grad(set_to_none=True)
    step = 0
    for pixels, target, _pid in loader:
        step += 1
        pixels = pixels.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if use_amp and autocast is not None:
            context = autocast("cuda", enabled=True)
        else:
            context = torch.no_grad() if not train else _null_context()
        with context:
            loss = F.cross_entropy(model(pixels), target)
        if train:
            backward = loss / float(accum)
            if scaler is not None:
                scaler.scale(backward).backward()
            else:
                backward.backward()
            if step % int(accum) == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach().cpu()) * int(target.shape[0])
        seen += int(target.shape[0])
    if train and step and step % int(accum) != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    if seen == 0:
        raise ProtocolError("época da CNN sem tile")
    return total / seen


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


def _loader(frame: pd.DataFrame, transform, batch_size: int, *, train: bool, seed: int, background=None):
    dataset = TileImages(frame, transform, background)
    sampler = None
    shuffle = False
    if train:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        sampler = WeightedRandomSampler(
            weights=tile_balance_weights(frame),
            num_samples=int(len(frame)),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=0,
    )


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
    if not groups:
        raise ProtocolError("a CNN não tem parâmetro treinável")
    return torch.optim.AdamW(groups, lr=float(lr))


def fit_curve(
    model: nn.Module,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    cfg: dict,
    *,
    epochs: int,
    seed: int,
    device: torch.device,
    micro: int,
    accum: int,
) -> list[float]:
    """Treina `epochs` épocas e devolve a perda de validação de cada uma. Sem métrica de teste."""
    opt = _adamw(model, lr=float(model._artigo_lr), weight_decay=float(cfg["cnn"]["weight_decay"]))
    losses = []
    history = []
    for epoch in range(1, int(epochs) + 1):
        train_loss = epoch_loss(
            model,
            _loader(train_frame, _transforms(cfg, train=True), micro, train=True, seed=seed + epoch),
            device,
            train=True,
            optimizer=opt,
            accum=accum,
        )
        val_loss = epoch_loss(
            model,
            _loader(val_frame, _transforms(cfg, train=False), micro, train=False, seed=seed),
            device,
            train=False,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        safe_log(f"epoca {epoch} perda_treino {train_loss:.6f} perda_val {val_loss:.6f}")
        losses.append(val_loss)
    assert_history_columns(history[0].keys())
    return losses


def _with_paths(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
    out = frame.copy()
    out["abs_path"] = [str(root / rel) for rel in out["tile_path"].astype(str)]
    return out


def _subset(frame: pd.DataFrame, patient_ids: list[str]) -> pd.DataFrame:
    keep = set(map(str, patient_ids))
    out = frame[frame["patient_id"].astype(str).isin(keep)].reset_index(drop=True)
    if out.empty:
        raise ProtocolError("subconjunto de pacientes sem tile")
    return out


@torch.no_grad()
def _predict_tiles(model, frame, cfg, device, micro) -> tuple[np.ndarray, list[str], np.ndarray]:
    model.eval()
    loader = _loader(frame, _transforms(cfg, train=False), micro, train=False, seed=0)
    probas = []
    ids: list[str] = []
    y_true = []
    for pixels, target, pid in loader:
        logits = model(pixels.to(device))
        probas.append(torch.softmax(logits, dim=1).cpu().numpy())
        ids.extend(list(pid))
        y_true.extend(int(v) for v in target.cpu().numpy())
    return np.concatenate(probas, axis=0), ids, np.asarray(y_true, dtype=int)


def run_cnn(
    *,
    cfg: dict,
    mode: str,
    tiles: pd.DataFrame,
    splits: dict,
    out_dir: Path,
    pretrained: bool = True,
    max_epochs: int | None = None,
) -> Path:
    if mode not in set(cfg["cnn"]["modes"]):
        raise ProtocolError(f"modo de CNN fora do protocolo: {mode}")
    if bool(cfg["cnn"]["class_weighted_loss"]):
        raise ProtocolError("a CNN não soma peso de classe ao sampler")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not bool(cfg.get("runtime", {}).get("allow_cpu")):
        raise ProtocolError("a CNN exige GPU; runtime.allow_cpu está desligado")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    micro = micro_batch_for(cfg, gpu_name)
    accum = accumulation_steps(cfg, micro)
    epochs_cap = int(max_epochs if max_epochs is not None else cfg["cnn"]["max_epochs"])
    root = Path(cfg["paths"]["data_root"])
    frame = _with_paths(tiles, root)
    model_name = f"resnet50_{mode}"
    out_dir = Path(out_dir)
    lr = float(cfg["cnn"]["lr"][mode])
    for rep in splits["repetitions"]:
        for fold in rep["folds"]:
            dest = out_dir / model_name / f"seed{rep['seed']}_fold{fold['fold']}.csv"
            if dest.exists():
                continue
            assert_disjoint_patients(fold["train"], fold["test"], where=model_name)
            curves = []
            for inner in fold["inner"]:
                set_seed(int(rep["seed"]) + int(fold["fold"]))
                model = build_resnet50(cfg, pretrained=pretrained)
                apply_train_mode(model, mode)
                assert_train_mode(model, mode)
                model._artigo_lr = lr  # taxa travada no YAML, lida por fit_curve
                model.to(device)
                curves.append(
                    fit_curve(
                        model,
                        _subset(frame, inner["train"]),
                        _subset(frame, inner["val"]),
                        cfg,
                        epochs=epochs_cap,
                        seed=int(rep["seed"]),
                        device=device,
                        micro=micro,
                        accum=accum,
                    )
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            chosen = choose_epoch(curves)
            set_seed(int(rep["seed"]) + 17 * (int(fold["fold"]) + 1))
            model = build_resnet50(cfg, pretrained=pretrained)
            apply_train_mode(model, mode)
            model._artigo_lr = lr
            model.to(device)
            opt = _adamw(model, lr, float(cfg["cnn"]["weight_decay"]))
            train_frame = _subset(frame, fold["train"])
            for epoch in range(1, chosen + 1):
                train_loss = epoch_loss(
                    model,
                    _loader(train_frame, _transforms(cfg, train=True), micro, train=True, seed=int(rep["seed"]) + epoch),
                    device,
                    train=True,
                    optimizer=opt,
                    accum=accum,
                )
                safe_log(f"epoca {epoch} perda_treino {train_loss:.6f}")
            proba, ids, _y = _predict_tiles(model, _subset(frame, fold["test"]), cfg, device, micro)
            mean = patient_mean_proba(proba, ids)
            uniq = frame.drop_duplicates("patient_id")
            labels = dict(zip(uniq["patient_id"].astype(str), uniq["label_idx"].astype(int)))
            ordered = list(mean.index.astype(str))
            oof = _oof_frame(model_name, rep["seed"], fold["fold"], ordered, labels, mean.to_numpy(), "cnn")
            record = {
                "model": model_name,
                "seed": int(rep["seed"]),
                "fold": int(fold["fold"]),
                "chosen_epoch": int(chosen),
                "inner_val_loss_mean": [float(x) for x in np.mean(np.asarray(curves), axis=0)],
                "train_patients": sorted(map(str, fold["train"])),
                "heldout_patients": sorted(map(str, fold["test"])),
                "checkpoint": "final_epoch",
            }
            assert_no_test_keys(record, where=model_name)
            ckpt = dest.parent / "checkpoints" / f"{dest.stem}.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save({"state_dict": model.state_dict(), "mode": mode, "train_patients": record["train_patients"]}, tmp)
            commit_new(tmp, ckpt)
            write_json_once(dest.with_suffix(".selection.json"), record)
            _write_fold_csv(dest, oof)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out_dir / model_name
