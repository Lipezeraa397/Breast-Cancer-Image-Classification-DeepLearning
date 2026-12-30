"""Probes congelados: etapa 05 (Phikon / ViT-B) e 051 (UNI v1 / ViT-L).

Com pool=cls_mean a cabeça vê cat(CLS, média dos patches): 1536 no Phikon e
2048 na UNI. encode_cls continua só com o CLS, para o MIL e para checkpoints
antigos. Não é fine-tune. O contrato `*.freeze: true` aborta na etapa 00.
"""

from __future__ import annotations

from lib.common import apply_torch_runtime, progress, project_root
from lib.hw_monitor import aggregate_stage_hardware, collect_csv_paths, spec_from_cfg

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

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
from lib.split import (
    PROTOCOL_CV,
    apply_fold,
    assert_patient_exclusive_splits,
    load_folds,
    n_folds_available,
    split_protocol,
)

Cfg = dict[str, Any]


@dataclass(frozen=True)
class ProbeSpec:
    section: str
    stage: str
    model_key: str
    label: str
    hf_id: str
    encoder: str  # hf_vit | timm_vit
    hidden_fallback: int
    ckpt_subdir: str
    cache_subdir: str
    summary_name: str
    notebook: str
    timm_hub: str | None = None
    timm_arch: str | None = None


PROBE_SPECS: dict[str, ProbeSpec] = {
    "phikon": ProbeSpec(
        section="phikon",
        stage="05",
        model_key="phikon",
        label="Phikon",
        hf_id="owkin/phikon",
        encoder="hf_vit",
        hidden_fallback=768,
        ckpt_subdir="phikon",
        cache_subdir="phikon_cache",
        summary_name="phikon_train_summary.json",
        notebook="05",
    ),
    "uni": ProbeSpec(
        section="uni",
        stage="051",
        model_key="uni",
        label="UNI v1",
        hf_id="MahmoodLab/UNI",
        encoder="timm_vit",
        hidden_fallback=1024,
        ckpt_subdir="uni",
        cache_subdir="uni_cache",
        summary_name="uni_train_summary.json",
        notebook="051",
        timm_hub="MahmoodLab/uni",
        timm_arch="vit_large_patch16_224",
    ),
}

_SECTION_ALIASES = {
    "phikon_probe": "phikon",
    "univ1": "uni",
    "uni_v1": "uni",
    "uni_probe": "uni",
}


def get_probe_spec(section: str) -> ProbeSpec:
    key = str(section or "phikon").strip().lower().replace("-", "_")
    key = _SECTION_ALIASES.get(key, key)
    spec = PROBE_SPECS.get(key)
    if spec is None:
        known = ", ".join(PROBE_SPECS)
        raise ValueError(f"probe desconhecida: {section!r}. Use {known}.")
    return spec


def is_frozen_probe_key(key: str) -> bool:
    k = str(key or "").strip().lower().replace("-", "_")
    k = _SECTION_ALIASES.get(k, k)
    return k in PROBE_SPECS


def _hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return str(tok) if tok else None


def _hf_cache_dir() -> str | None:
    return os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")


def _load_hf_vit(hf_id: str) -> nn.Module:
    from transformers import ViTModel

    kw: dict[str, Any] = {"add_pooling_layer": False}
    token = _hf_token()
    if token:
        kw["token"] = token
    cache = _hf_cache_dir()
    if cache:
        kw["cache_dir"] = cache
    return ViTModel.from_pretrained(hf_id, **kw)


def _load_timm_uni(spec: ProbeSpec, hf_id: str) -> nn.Module:
    """Carrega UNI v1 (ViT-L/16 DINOv2) via timm, como no card da Mahmood Lab.

    O repositório é gated: sem aceite + HF_TOKEN o download falha. Mensagem
    abaixo aponta o URL, não o stack do timm.
    """
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "UNI v1 precisa do pacote timm. Instale com: pip install 'timm>=1.0'"
        ) from exc
    from huggingface_hub import hf_hub_download

    hub = spec.timm_hub or hf_id
    arch = spec.timm_arch or "vit_large_patch16_224"
    token = _hf_token()
    cache = _hf_cache_dir()
    gated_hint = (
        f"{spec.label} é gated. Aceite os termos em https://huggingface.co/{hf_id} "
        "e defina HF_TOKEN (ou HUGGING_FACE_HUB_TOKEN)."
    )

    try:
        # HF_HOME / HUGGINGFACE_HUB_CACHE já apontam para results/hf_cache.
        return timm.create_model(
            f"hf-hub:{hub}",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
            num_classes=0,
        )
    except Exception as first:
        try:
            dl_kw: dict[str, Any] = {"repo_id": hf_id, "filename": "pytorch_model.bin"}
            if token:
                dl_kw["token"] = token
            if cache:
                dl_kw["cache_dir"] = cache
            local = hf_hub_download(**dl_kw)
        except Exception as exc:
            raise RuntimeError(f"Não deu para baixar {hf_id}. {gated_hint} Erro: {exc}") from first
        model = timm.create_model(
            arch,
            img_size=224,
            patch_size=16,
            init_values=1e-5,
            num_classes=0,
            dynamic_img_size=True,
        )
        state = torch.load(local, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        return model


class FrozenEncoderProbe(nn.Module):
    """Encoder congelado + Linear(CLS → n_classes). Phikon (ViT-B) ou UNI v1 (ViT-L)."""

    def __init__(
        self,
        num_classes: int = 5,
        *,
        section: str = "phikon",
        hf_id: str | None = None,
        freeze: bool = True,
        tiny: bool = False,
        pool: str = "cls",
        dropout: float = 0.4,
    ):
        super().__init__()
        self.spec = get_probe_spec(section)
        self.tiny = bool(tiny)
        self.encoder = self.spec.encoder
        hid = int(self.spec.hidden_fallback)
        if tiny:
            self.backbone = None
            self.hidden = hid
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.proj = nn.Linear(3, hid)
        else:
            rid = str(hf_id or self.spec.hf_id)
            if self.encoder == "hf_vit":
                self.backbone = _load_hf_vit(rid)
                self.hidden = int(self.backbone.config.hidden_size)
            else:
                self.backbone = _load_timm_uni(self.spec, rid)
                self.hidden = int(getattr(self.backbone, "num_features", None) or hid)
            if freeze:
                for p in self.backbone.parameters():
                    p.requires_grad = False
        self.pool_mode = "cls"
        feat = int(self.hidden)
        if (not tiny) and str(pool).strip().lower() == "cls_mean":
            self.pool_mode = "cls_mean"
            feat = int(self.hidden) * 2
            self.norm = nn.LayerNorm(feat)
            self.drop = nn.Dropout(float(dropout))
        self.feature_dim = feat
        self.classifier = nn.Linear(self.feature_dim, int(num_classes))

    def encode_cls(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.tiny:
            z = self.pool(pixel_values).flatten(1)
            return self.proj(z)
        if self.encoder == "hf_vit":
            out = self.backbone(pixel_values=pixel_values)
            return out.last_hidden_state[:, 0, :]
        feat = self.backbone.forward_features(pixel_values)
        if feat.ndim == 3:
            return feat[:, 0, :]
        return feat

    def _tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.encoder == "hf_vit":
            return self.backbone(pixel_values=pixel_values).last_hidden_state
        return self.backbone.forward_features(pixel_values)

    def encode_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """cat(CLS, média dos patch tokens). encode_cls continua só com o CLS."""
        if self.tiny or self.pool_mode != "cls_mean":
            return self.encode_cls(pixel_values)
        tokens = self._tokens(pixel_values)
        if tokens.ndim != 3 or int(tokens.shape[1]) < 2:
            cls = tokens if tokens.ndim == 2 else tokens[:, 0, :]
            return torch.cat([cls, cls], dim=1)
        cls = tokens[:, 0, :]
        patches = tokens[:, 1:, :].mean(dim=1)
        return torch.cat([cls, patches], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.tiny:
            return self.classifier(self.encode_cls(pixel_values))
        if self.backbone is not None:
            for p in self.backbone.parameters():
                if p.requires_grad:
                    raise RuntimeError(f"{self.spec.label} backbone não pode ter requires_grad=True")
        if self.pool_mode == "cls_mean":
            feat = self.drop(self.norm(self.encode_tokens(pixel_values)))
        else:
            feat = self.encode_cls(pixel_values)
        return self.classifier(feat)


class PhikonProbe(FrozenEncoderProbe):
    """Alias da etapa 05 — mil.py e o notebook 05 continuam importando este nome."""

    def __init__(
        self,
        num_classes: int = 5,
        *,
        hf_id: str = "owkin/phikon",
        freeze: bool = True,
        tiny: bool = False,
    ):
        super().__init__(num_classes, section="phikon", hf_id=hf_id, freeze=freeze, tiny=tiny)


def assert_frozen(model: FrozenEncoderProbe) -> None:
    if model.tiny or model.backbone is None:
        return
    trainable = [n for n, p in model.backbone.named_parameters() if p.requires_grad]
    if trainable:
        label = getattr(getattr(model, "spec", None), "label", None) or "probe"
        raise RuntimeError(f"Backbone {label} descongelado: {trainable[:5]}")


def _section_cfg(cfg: Cfg, spec: ProbeSpec) -> dict[str, Any]:
    return dict(cfg.get(spec.section) or {})


def _probe_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Weight decay na linear. LayerNorm fica com weight decay 0."""
    groups = []
    norm = getattr(model, "norm", None)
    if norm is not None:
        params = [p for p in norm.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "weight_decay": 0.0, "lr": float(lr)})
    groups.append(
        {
            "params": [p for p in model.classifier.parameters() if p.requires_grad],
            "weight_decay": float(weight_decay),
            "lr": float(lr),
        }
    )
    return torch.optim.AdamW(groups, lr=float(lr), weight_decay=0.0)


def _probe_criterion(cfg: Cfg, sec: dict, train_df, n_classes: int, device, tag: str) -> nn.Module:
    loss_name = str(sec.get("loss") or "logit_adjust")
    if loss_name != "ce" and bool(sec.get("use_class_weights", False)):
        print(f"[{tag}] use_class_weights ignorado porque loss={loss_name}.")
    patients = train_df.drop_duplicates("patient_id") if "patient_id" in train_df.columns else train_df
    return build_criterion(
        loss=loss_name,
        patient_labels=patients["label_idx"].tolist() if len(patients) else [],
        num_classes=n_classes,
        tau=float(sec.get("logit_adjust_tau") or 1.0),
        gamma=float(sec.get("focal_gamma") or 2.0),
        use_class_weights=bool(sec.get("use_class_weights", False)),
        tile_labels=train_df["label_idx"].tolist() if len(train_df) else [],
        device=device,
    )


def _build_probe(cfg: Cfg, spec: ProbeSpec, *, tiny: bool) -> FrozenEncoderProbe:
    sec = _section_cfg(cfg, spec)
    n_classes = int(cfg.get("num_classes") or 5)
    return FrozenEncoderProbe(
        n_classes,
        section=spec.section,
        hf_id=str(sec.get("hf_id") or spec.hf_id),
        freeze=True,
        tiny=tiny,
        pool=str(sec.get("pool") or "cls"),
        dropout=float(sec.get("dropout") or 0.4),
    )


def train_probe(
    cfg: Cfg,
    df,
    *,
    out_dir: Path,
    device,
    epochs: Optional[int] = None,
    max_tiles: Optional[int] = None,
    tiny: bool = False,
    force: bool = False,
    run_test: bool = True,
    section: str = "phikon",
) -> dict[str, Any]:
    spec = get_probe_spec(section)
    sec = _section_cfg(cfg, spec)
    tag = spec.model_key
    if not tiny and not bool(sec.get("freeze", True)):
        raise ValueError(f"Contrato: {spec.section}.freeze deve ser true (probe, não fine-tune).")
    n_classes = int(cfg.get("num_classes") or 5)
    seed = int(cfg.get("seed") or 42)
    ep = int(epochs if epochs is not None else sec.get("epochs") or 10)
    resume = bool(sec.get("resume", True)) and not force
    fingerprint = train_fingerprint(cfg, spec.section)

    if (not force) and is_training_complete(out_dir, ep, fingerprint):
        print(f"[{tag}] checkpoint completo (>= {ep} épocas). Sem retreino.")
        summary = load_train_summary(out_dir)
        summary["model_key"] = tag
        return summary
    assert_resume_allowed(out_dir, fingerprint, force)

    train_df = cap_df(subset_split(df, "train"), max_tiles, seed)
    val_df = cap_df(subset_split(df, "val"), max_tiles, seed)
    test_df = cap_df(subset_split(df, "test"), max_tiles, seed)
    bs = int(sec.get("batch_size") or 8)
    accum = max(1, int(sec.get("accumulate_grad") or 1))
    sampler = None
    if bool(sec.get("use_weighted_sampler", False)) and len(train_df):
        sampler = make_balanced_sampler(train_df, seed)
    train_loader = make_loader(
        train_df, cfg, is_training=True, batch_size=bs, sampler=sampler, shuffle=sampler is None
    )
    val_loader = make_loader(val_df, cfg, is_training=False, batch_size=bs)
    test_loader = make_loader(test_df, cfg, is_training=False, batch_size=bs)

    model = _build_probe(cfg, spec, tiny=tiny).to(device)
    assert_frozen(model)

    lr = float(sec.get("lr") or 1e-3)
    wd = float(sec.get("weight_decay") or 0.01)
    opt = _probe_optimizer(model, lr, wd)
    sched = WarmupCosine(opt, warmup_epochs=int(sec.get("warmup_epochs") or 0), total_epochs=ep)
    criterion = _probe_criterion(cfg, sec, train_df, n_classes, device, tag)

    def _keep_backbone_eval(m: nn.Module) -> None:
        if not tiny and getattr(m, "backbone", None) is not None:
            m.backbone.eval()

    result = fit(
        model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        out_dir=out_dir,
        device=device,
        model_key=tag,
        epochs=ep,
        optimizer=opt,
        scheduler=sched,
        criterion=criterion,
        n_classes=n_classes,
        accumulate=accum,
        force=force,
        resume=resume,
        before_train_step=_keep_backbone_eval,
        checkpoint_metric=str(sec.get("checkpoint_metric") or "val_f1_tile"),
        run_test=run_test,
        section=spec.section,
        fingerprint=fingerprint,
    )
    result["n_train"] = int(len(train_df))
    result["n_val"] = int(len(val_df))
    result["n_test"] = int(len(test_df))
    result["cache_embeddings"] = False
    result["augment_in_train"] = True
    result["encoder"] = spec.encoder
    result["hf_id"] = str(sec.get("hf_id") or spec.hf_id)
    return result


# -----------------------------------------------------------------------------
# Caminho alternativo: cache de embeddings CLS (opt-in)
# -----------------------------------------------------------------------------
# Com o encoder congelado, o caminho padrão faz o ViT rodar sobre todos os
# tiles em TODAS as épocas — ~10× mais trabalho do que um probe linear precisa.
# A razão pela qual isso não é puro desperdício é o augment: `is_training=True`
# muda o tile a cada época, então as features também mudam.
#
# Ligar `{section}.cache_embeddings: true` troca o protocolo:
#   - o CLS é extraído UMA vez, SEM augment (transform de validação);
#   - as 10 épocas treinam só a cabeça linear sobre features fixas.
# É o probe linear clássico da literatura, e fica ~10× mais rápido, mas NÃO é
# numericamente igual ao caminho padrão. Por isso o default é false: a troca
# tem de ser uma decisão registada no escrito, não um efeito colateral.
# -----------------------------------------------------------------------------


class CachedProbeHead(nn.Module):
    """Cabeça sobre embeddings pré-extraídos.

    Com pool cls_mean os nomes `norm` e `classifier` coincidem com
    FrozenEncoderProbe, para o load_probe reconstruir o ViT a partir do Hub.
    """

    def __init__(self, hidden: int, num_classes: int, dropout: float = 0.0, use_norm: bool = False):
        super().__init__()
        self.pool_mode = "cls_mean" if use_norm else "cls"
        if use_norm:
            self.norm = nn.LayerNorm(int(hidden))
            self.drop = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(int(hidden), int(num_classes))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if self.pool_mode == "cls_mean":
            feats = self.drop(self.norm(feats))
        return self.classifier(feats)


class _EmbeddingTiles(torch.utils.data.Dataset):
    """Entrega (embedding, label, path, patient_id) no lugar da imagem."""

    def __init__(self, feats, df):
        self.feats = feats
        self.labels = df["label_idx"].astype(int).tolist()
        self.paths = df["path"].astype(str).tolist()
        self.patients = (
            df["patient_id"].astype(str).tolist() if "patient_id" in df.columns else [""] * len(df)
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return torch.as_tensor(self.feats[i]), int(self.labels[i]), self.paths[i], self.patients[i]


def embedding_cache_dir(section: str = "phikon") -> Path:
    spec = get_probe_spec(section)
    return project_root() / "results" / spec.cache_subdir


def embedding_cache_tag(cfg: Cfg, df, *, section: str = "phikon") -> str:
    """Fingerprint do cache: modelo, resolução e conjunto exato de tiles."""
    import hashlib

    spec = get_probe_spec(section)
    sec = _section_cfg(cfg, spec)
    paths = sorted(df["path"].astype(str).tolist())
    h = hashlib.md5("\n".join(paths).encode("utf-8", errors="replace")).hexdigest()[:16]
    payload = {
        "v": 2,
        "section": spec.section,
        "hf_id": str(sec.get("hf_id") or spec.hf_id),
        "token": str(sec.get("token") or "cls"),
        "pool": str(sec.get("pool") or "cls"),
        "image_size": int((cfg.get("data") or {}).get("image_size") or 224),
        "n_tiles": int(len(paths)),
        "paths_md5": h,
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def build_embedding_cache(cfg: Cfg, df, *, device, force: bool = False, section: str = "phikon"):
    """Extrai (uma vez) o CLS de cada tile. Devolve array alinhado a `df`."""
    import numpy as np

    spec = get_probe_spec(section)
    tag_name = spec.model_key
    cache_dir = embedding_cache_dir(spec.section)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = embedding_cache_tag(cfg, df, section=spec.section)
    npz = cache_dir / f"cls_{tag}.npy"
    meta_p = cache_dir / f"cls_{tag}.json"

    order = df["path"].astype(str).tolist()
    if (not force) and npz.is_file() and meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("tag") == tag and int(meta.get("n") or -1) == len(order):
                feats = np.load(npz, mmap_mode="r")
                if feats.shape[0] == len(order):
                    print(f"[{tag_name}] cache de embeddings reaproveitado: {npz.name} {feats.shape}")
                    return feats, {"tag": tag, "path": str(npz), "reused": True}
        except Exception:
            pass

    sec = _section_cfg(cfg, spec)
    model = _build_probe(cfg, spec, tiny=False).to(device)
    assert_frozen(model)
    model.eval()

    bs = int(sec.get("batch_size") or 8)
    loader = make_loader(df, cfg, is_training=False, batch_size=bs, shuffle=False)
    feats = np.zeros((len(order), int(model.feature_dim)), dtype=np.float32)
    encode = model.encode_tokens if model.pool_mode == "cls_mean" else model.encode_cls
    i = 0
    desc = f"{spec.notebook} — extrair {model.pool_mode} (uma vez)"
    with torch.no_grad():
        for xb, _y, _p, _pid in progress(loader, desc=desc, leave=True):
            z = encode(xb.to(device, non_blocking=True))
            arr = z.detach().float().cpu().numpy()
            feats[i : i + arr.shape[0]] = arr
            i += arr.shape[0]
    if i != len(order):
        raise RuntimeError(f"cache incompleto: {i} de {len(order)} tiles")
    del model
    if getattr(device, "type", "") == "cuda":
        torch.cuda.empty_cache()

    np.save(npz, feats)
    meta_p.write_text(
        json.dumps({"tag": tag, "n": len(order), "dim": int(feats.shape[1])}, indent=2),
        encoding="utf-8",
    )
    print(f"[{tag_name}] embeddings extraídos e gravados: {npz} {feats.shape}")
    return feats, {"tag": tag, "path": str(npz), "reused": False}


def train_probe_cached(
    cfg: Cfg,
    df,
    *,
    out_dir: Path,
    device,
    epochs: Optional[int] = None,
    force: bool = False,
    run_test: bool = True,
    section: str = "phikon",
) -> dict[str, Any]:
    """Probe linear sobre CLS pré-extraído (sem augment)."""
    from torch.utils.data import DataLoader

    spec = get_probe_spec(section)
    sec = _section_cfg(cfg, spec)
    n_classes = int(cfg.get("num_classes") or 5)
    ep = int(epochs if epochs is not None else sec.get("epochs") or 10)
    resume = bool(sec.get("resume", True)) and not force
    fingerprint = train_fingerprint(cfg, spec.section)
    if (not force) and is_training_complete(out_dir, ep, fingerprint):
        print(f"[{spec.model_key}] checkpoint completo (>= {ep} épocas). Sem retreino.")
        summary = load_train_summary(out_dir)
        summary["model_key"] = spec.model_key
        return summary
    assert_resume_allowed(out_dir, fingerprint, force)

    df = df.reset_index(drop=True)
    feats, meta = build_embedding_cache(cfg, df, device=device, force=force, section=spec.section)

    idx_by_split = {
        s: df.index[df["split"].astype(str).str.lower() == s].to_numpy() for s in ("train", "val", "test")
    }
    bs = max(64, int(sec.get("batch_size") or 8) * 8)

    def _loader(split: str, shuffle: bool, sampler=None) -> DataLoader:
        ix = idx_by_split[split]
        sub = df.loc[ix].reset_index(drop=True)
        ds = _EmbeddingTiles(feats[ix], sub)
        kw: dict[str, Any] = {"batch_size": bs, "num_workers": 0}
        if sampler is not None:
            kw["sampler"] = sampler
        else:
            kw["shuffle"] = shuffle
        return DataLoader(ds, **kw)

    train_sub = df.loc[idx_by_split["train"]].reset_index(drop=True)
    sampler = None
    if bool(sec.get("use_weighted_sampler", False)) and len(train_sub):
        sampler = make_balanced_sampler(train_sub, int(cfg.get("seed") or 42))
    train_loader = _loader("train", True, sampler)
    val_loader = _loader("val", False)
    test_loader = _loader("test", False)

    use_norm = str(sec.get("pool") or "cls").strip().lower() == "cls_mean"
    model = CachedProbeHead(
        int(feats.shape[1]),
        n_classes,
        dropout=float(sec.get("dropout") or 0.4),
        use_norm=use_norm,
    ).to(device)
    opt = _probe_optimizer(model, float(sec.get("lr") or 1e-3), float(sec.get("weight_decay") or 0.01))
    sched = WarmupCosine(opt, warmup_epochs=int(sec.get("warmup_epochs") or 0), total_epochs=ep)
    criterion = _probe_criterion(cfg, sec, train_sub, n_classes, device, spec.model_key)

    result = fit(
        model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        out_dir=out_dir,
        device=device,
        model_key=spec.model_key,
        epochs=ep,
        optimizer=opt,
        scheduler=sched,
        criterion=criterion,
        n_classes=n_classes,
        accumulate=1,
        force=force,
        resume=resume,
        checkpoint_metric=str(sec.get("checkpoint_metric") or "val_f1_tile"),
        run_test=run_test,
        section=spec.section,
        fingerprint=fingerprint,
    )
    result["n_train"] = int(len(idx_by_split["train"]))
    result["n_val"] = int(len(idx_by_split["val"]))
    result["n_test"] = int(len(idx_by_split["test"]))
    result["cache_embeddings"] = True
    result["cache_tag"] = meta["tag"]
    result["cache_path"] = meta["path"]
    result["augment_in_train"] = False
    result["encoder"] = spec.encoder
    result["hf_id"] = str(sec.get("hf_id") or spec.hf_id)
    return result


def load_probe(
    cfg: Cfg,
    ckpt_path: Path,
    device,
    *,
    tiny: bool = False,
    section: str | None = None,
) -> FrozenEncoderProbe:
    path = Path(ckpt_path)
    if section is None:
        blob = str(path).replace("\\", "/").lower()
        section = "uni" if "/uni/" in blob or blob.endswith("/uni") else "phikon"
    spec = get_probe_spec(section)
    packed = torch.load(path, map_location=device, weights_only=False)
    state = packed["model"] if isinstance(packed, dict) and "model" in packed else packed
    sec = _section_cfg(cfg, spec)
    pool = str(sec.get("pool") or "cls")
    model = _build_probe(cfg, spec, tiny=tiny).to(device)
    width = None
    if isinstance(state, dict) and "classifier.weight" in state:
        width = int(state["classifier.weight"].shape[1])
    if width is not None and int(model.classifier.in_features) != width:
        alt = "cls" if width == int(model.hidden) else pool
        if alt != getattr(model, "pool_mode", "cls"):
            print(
                f"[{spec.model_key}] checkpoint com cabeça {width}d; "
                f"a config pede {model.feature_dim}d ({model.pool_mode}). A carregar pool={alt}."
            )
            model = FrozenEncoderProbe(
                int(cfg.get("num_classes") or 5),
                section=spec.section,
                hf_id=str(sec.get("hf_id") or spec.hf_id),
                freeze=True,
                tiny=tiny,
                pool=alt,
                dropout=float(sec.get("dropout") or 0.4),
            ).to(device)
    current = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state.items():
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            filtered[key] = value
        else:
            skipped.append(key)
    if skipped:
        print(f"[{spec.model_key}] chaves ignoradas no load (shape ou nome): {skipped[:6]}")
    model.load_state_dict(filtered, strict=False)
    assert_frozen(model)
    model.eval()
    return model


def run_frozen_probe(
    cfg: Cfg,
    *,
    section: str = "phikon",
    force: bool = False,
    epochs: Optional[int] = None,
    extra_epochs: Optional[int] = None,
    tiny: bool = False,
    only_folds: Optional[list[int]] = None,
) -> Cfg:
    """Treina só a cabeça linear. Recusa fine-tune do ViT.

    No protocolo oficial (validação cruzada) treina uma probe por fold em
    `results/checkpoints/<modelo>/fold<k>/` e consolida `predicoes_tile_oof.csv`.
    Resume last.pt. extra_epochs continua a partir do checkpoint.
    """
    spec = get_probe_spec(section)
    sec = _section_cfg(cfg, spec)
    freeze = bool(sec.get("freeze", True))
    if not freeze:
        raise ValueError(f"Contrato: {spec.section}.freeze deve ser true (probe, não fine-tune).")
    apply_torch_runtime(cfg)
    df = load_universe(cfg)
    device = get_device()
    base_dir = project_root() / "results" / "checkpoints" / spec.ckpt_subdir
    protocol = split_protocol(cfg)
    if protocol != PROTOCOL_CV:
        assert_patient_exclusive_splits(df)
    use_cache = bool(sec.get("cache_embeddings", False)) and not tiny
    tag = spec.model_key
    if spec.section == "uni" and not tiny:
        tok = _hf_token()
        print(
            f"[uni] encoder {spec.hf_id} (ViT-L/16, ~307 M, congelado). "
            "Aceite os termos no Hugging Face e use HF_TOKEN se o peso ainda não estiver em cache."
        )
        if not tok:
            print("[uni] HF_TOKEN não definido — o download gated falha se o modelo não estiver em cache.")
    if use_cache:
        print(
            f"[{tag}] cache_embeddings=true → CLS extraído uma vez, SEM augment. "
            "Protocolo diferente do default; registe isso no escrito."
        )

    def _train(frame, out_dir: Path, run_tag: str) -> dict[str, Any]:
        ep = int(epochs if epochs is not None else sec.get("epochs") or 10)
        if extra_epochs:
            done = read_last_epoch(ckpt_paths(out_dir)["last"])
            ep = int(done) + int(extra_epochs)
            print(f"[{run_tag}] extra_epochs={extra_epochs} → alvo {ep} (last={done})")
        fn = train_probe_cached if use_cache else train_probe
        kw: dict[str, Any] = {"section": spec.section}
        if not use_cache:
            kw["tiny"] = tiny
        return fn(cfg, frame, out_dir=out_dir, device=device, epochs=ep, force=force, **kw)

    bar_desc = f"{spec.notebook} — {spec.label} probe"
    if protocol != PROTOCOL_CV:
        with progress(total=1, desc=bar_desc) as pbar:
            result = _train(df, base_dir, tag)
            pbar.update(1)
        out = {
            "ok": True,
            "status": result.get("status") or "ok",
            "stage": spec.stage,
            "protocol": protocol,
            "device": str(device),
            "model_key": tag,
            **{k: v for k, v in result.items() if k != "history"},
            "history": result.get("history"),
            "curve_path": result.get("curve_path"),
        }
        print("=" * 64)
        print(f"{spec.notebook} - {spec.label.upper()} PROBE CONGELADO (hold-out)")
        print("=" * 64)
        print(
            f"best_val_f1={out.get('best_val_f1')}  ep={out.get('best_epoch')}  "
            f"test_f1_tile={out.get('test_f1_tile')}  test_acc_tile={out.get('test_acc_tile')}  "
            f"test_f1_pac={out.get('test_f1_patient')}"
        )
        print(f"ckpt {out.get('best_path')}")
        print("=" * 64)
    else:
        folds_tab = load_folds(cfg)
        total = n_folds_available(folds_tab)
        fold_ids = [int(f) for f in (only_folds if only_folds is not None else range(total))]
        per_fold: dict[str, Any] = {}
        with progress(total=len(fold_ids), desc=f"{bar_desc} (folds)") as pbar:
            for fi in fold_ids:
                fold_df = apply_fold(df, folds_tab, fi)
                assert_patient_exclusive_splits(fold_df)
                res = _train(fold_df, base_dir / f"fold{fi}", f"{tag} fold{fi}")
                per_fold[str(fi)] = {k: v for k, v in res.items() if k != "history"}
                per_fold[str(fi)]["history"] = res.get("history")
                per_fold[str(fi)]["fold"] = int(fi)
                if device.type == "cuda":
                    import torch as _t

                    _t.cuda.empty_cache()
                pbar.update(1)
        vals = [
            float(r.get("best_val_f1") or 0.0)
            for r in per_fold.values()
            if r.get("best_val_f1") is not None
        ]
        out = {
            "ok": True,
            "status": "ok",
            "stage": spec.stage,
            "protocol": protocol,
            "device": str(device),
            "model_key": tag,
            "folds": per_fold,
            "folds_trained": fold_ids,
            "mean_best_val_f1": round(sum(vals) / len(vals), 4) if vals else None,
            "cache_embeddings": use_cache,
        }
        if len(fold_ids) == total:
            out.update(consolidate_oof_predictions(base_dir, fold_ids))
        else:
            print(
                f"[{tag}] só {len(fold_ids)} de {total} folds treinados; "
                "OOF não consolidado (rode os folds restantes)."
            )
        print("=" * 64)
        print(f"{spec.notebook} - {spec.label.upper()} PROBE CONGELADO (validacao cruzada)")
        print("=" * 64)
        for fi in sorted(per_fold, key=lambda k: int(k)):
            r = per_fold[fi]
            print(
                f"  fold {fi}: best_val_f1={r.get('best_val_f1')}  ep={r.get('best_epoch')}  "
                f"test_f1_tile={r.get('test_f1_tile')}  test_acc_tile={r.get('test_acc_tile')}  "
                f"test_f1_pac={r.get('test_f1_patient')}"
            )
        print(f"val_f1 medio = {out.get('mean_best_val_f1')}")
        if out.get("oof_path"):
            print(
                f"OOF: {out.get('oof_n_patients')} pacientes, {out.get('oof_n_tiles')} tiles, "
                f"F1-tile={out.get('oof_f1_tile')}  acc-tile={out.get('oof_acc_tile')}"
            )
            print(f"preds {out.get('oof_path')}")
        else:
            print("OOF: pendente — faltam folds")
        print("=" * 64)
    from lib.train_panel import collect_panel_figs

    out["panel_figs"] = [p for _, p in collect_panel_figs(out)]
    dest = project_root() / "results" / "relatorios"
    dest.mkdir(parents=True, exist_ok=True)
    out["hw_stage"] = aggregate_stage_hardware(
        csv_paths=collect_csv_paths(out),
        dest_dir=dest,
        stage=f"{spec.stage}_{spec.model_key}",
        spec=spec_from_cfg(cfg),
        title=f"Etapa {spec.notebook} — {spec.label} · máquina no treino",
    )
    if not (out["hw_stage"] or {}).get("ok"):
        print(
            f"[{spec.notebook}] sem system_health.csv — folds reutilizados de uma corrida sem logger. "
            "Rode com extra_epochs=1 ou force=True para amostrar a máquina."
        )
    (dest / spec.summary_name).write_text(
        json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2, default=str),
        encoding="utf-8",
    )
    return out


def run_train_probe(
    cfg: Cfg,
    *,
    force: bool = False,
    epochs: Optional[int] = None,
    extra_epochs: Optional[int] = None,
    tiny: bool = False,
    only_folds: Optional[list[int]] = None,
) -> Cfg:
    """Etapa 05 — Phikon probe congelado. Assinatura estável do notebook 05."""
    return run_frozen_probe(
        cfg,
        section="phikon",
        force=force,
        epochs=epochs,
        extra_epochs=extra_epochs,
        tiny=tiny,
        only_folds=only_folds,
    )


def run_train_uni(
    cfg: Cfg,
    *,
    force: bool = False,
    epochs: Optional[int] = None,
    extra_epochs: Optional[int] = None,
    tiny: bool = False,
    only_folds: Optional[list[int]] = None,
) -> Cfg:
    """Etapa 051 — UNI v1 probe congelado (mesmo protocolo do Phikon)."""
    return run_frozen_probe(
        cfg,
        section="uni",
        force=force,
        epochs=epochs,
        extra_epochs=extra_epochs,
        tiny=tiny,
        only_folds=only_folds,
    )
