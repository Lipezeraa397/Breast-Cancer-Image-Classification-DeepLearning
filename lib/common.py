"""Loader do YAML, detecção de máquina e merge do perfil de hardware.

Única fonte para seed, paths e knobs 4050/1080/5060. Sem IPython.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

Cfg = dict[str, Any]

PROFILE_KEYS = ("i7_13650hx_rtx4050", "r9_9900x_gtx1080", "i7_3820_rtx5060")
_OVERLAY = ("qc", "tumor", "cnn", "phikon", "uni", "mil")

STAGES = (
    ("00", "config_hardware", "lib.common"),
    ("01", "dados_qc", "lib.qc"),
    ("02", "split", "lib.split"),
    ("03", "filtro_tumoral", "lib.tumor"),
    ("04", "treino_cnns", "lib.train_cnn"),
    ("05", "phikon_probe", "lib.train_probe"),
    ("051", "uni_probe", "lib.train_probe"),
    ("06", "voto_paciente", "lib.aggregate"),
    ("07", "venn_gradcam", "lib.explain"),
    ("08", "fundos", "lib.backgrounds"),
    ("09", "mil", "lib.mil"),
    ("10", "laudo", "lib.laudo"),
)


def project_root() -> Path:
    """Pasta Projeto PAM50/ (contém configs/ e lib/)."""
    return Path(__file__).resolve().parent.parent


def default_yaml_path() -> Path:
    return project_root() / "configs" / "default.yaml"


def resolve(cfg: Cfg, key_or_path: str) -> Path:
    """Resolve path relativo à raiz do projeto; absoluta fica como está."""
    raw = key_or_path
    paths = cfg.get("paths") or {}
    if raw in paths and isinstance(paths[raw], str):
        raw = paths[raw]
    p = Path(str(raw))
    if p.is_absolute():
        return p
    return project_root() / p


def apply_project_caches(cfg: Cfg | None = None) -> dict[str, str]:
    """Desvia HuggingFace, Torch, Xet e TEMP para `results/` neste projeto (D:).

    Sem isto, Hub/Xet e o tempfile do Windows gravariam no SSD C: e travavam
    a máquina. Tem de correr **antes** de importar `datasets` / `transformers`
    / `torch`. `load_cfg` chama outra vez depois do YAML.
    """
    root = project_root()
    paths = (cfg or {}).get("paths") or {}

    def _abs(raw: str, default: str) -> Path:
        p = Path(str(paths.get(raw) or default))
        return p if p.is_absolute() else root / p

    hf = _abs("hf_cache", "results/hf_cache")
    th = _abs("torch_cache", "results/torch_cache")
    tmp = _abs("tmp_dir", "results/tmp")
    ds, hub, trf, xet = hf / "datasets", hf / "hub", hf / "transformers", hf / "xet"
    for p in (hf, ds, hub, trf, xet, th, tmp):
        p.mkdir(parents=True, exist_ok=True)
    mapping = {
        "HF_HOME": str(hf),
        "HF_DATASETS_CACHE": str(ds),
        "HUGGINGFACE_HUB_CACHE": str(hub),
        "HF_HUB_CACHE": str(hub),
        "TRANSFORMERS_CACHE": str(trf),
        "HF_XET_CACHE": str(xet),
        "TORCH_HOME": str(th),
        "TEMP": str(tmp),
        "TMP": str(tmp),
        "TMPDIR": str(tmp),
    }
    for key, val in mapping.items():
        os.environ[key] = val
    tempfile.tempdir = str(tmp)
    if cfg is not None:
        print(f"[cache] HuggingFace -> {hf}")
        print(f"[cache] Torch       -> {th}")
        print(f"[cache] TEMP/Xet    -> {tmp} | {xet}")
    return mapping


def progress(iterable=None, *, total: int | None = None, desc: str | None = None, **kwargs):
    """Barra tqdm.auto (widget no Jupyter, texto no terminal). Sem tqdm, devolve o iterável cru."""
    kwargs.setdefault("leave", True)
    kwargs.setdefault("dynamic_ncols", True)
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        if iterable is None:

            class _Dummy:
                def update(self, n: int = 1) -> None:
                    return None

                def close(self) -> None:
                    return None

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    return None

            return _Dummy()
        return iterable
    if iterable is None:
        return _tqdm(total=total, desc=desc, **kwargs)
    return _tqdm(iterable, total=total, desc=desc, **kwargs)


def stage_pending(stage_id: str, fn_name: str, expected_out: str | None = None) -> Cfg:
    return {
        "ok": False,
        "status": "esqueleto",
        "stage": stage_id,
        "message": f"{fn_name} ainda não implementada.",
        "expected_out": expected_out,
    }


# -----------------------------------------------------------------------------
# Chaves do YAML cujo comportamento é FIXO no código
# -----------------------------------------------------------------------------
# Várias chaves existiam no YAML sem nenhum módulo as ler: quem lesse o
# ficheiro para escrever a metodologia descreveria coisas que o código não faz.
# Em vez de as apagar (elas documentam o contrato), a etapa 00 agora confirma
# que estão no único valor que o código implementa. Mudar uma delas passa a
# dar erro imediato, em vez de treinar 20 h com uma configuração ignorada.
#
# Formato: (caminho.na.config, valor_implementado, porquê)
# -----------------------------------------------------------------------------
FIXED_CONFIG: tuple[tuple[str, Any, str], ...] = (
    ("splits.unit", "patient_id", "o split é sempre por paciente"),
    (
        "splits.fold_val",
        "stratified_shuffle",
        "a val de cada fold é sorteada proporcionalmente dentro de cada estrato "
        "(PAM50 × sítio), e a etapa 02 aborta se alguma classe do treino ficar fora",
    ),
    ("qc.allow_partial", False, "download parcial não é suportado; use qc.require_all_sites"),
    ("data.use_rrc", False, "RandomResizedCrop não é aplicado — o tile DeepMED já é recorte"),
    ("cnn.checkpoint_mode", "max", "o melhor checkpoint é sempre o de métrica máxima"),
    ("cnn.scheduler", "cosine", "o scheduler é warmup linear + CosineAnnealingLR"),
    ("cnn.freeze_backbone", False, "congelamento parcial do backbone não implementado"),
    ("cnn.freeze_backbone_epochs", 0, "idem: freeze_backbone não implementado"),
    ("phikon.checkpoint_mode", "max", "o melhor checkpoint é sempre o de métrica máxima"),
    ("phikon.freeze", True, "contrato: o Phikon é probe congelado, não fine-tune"),
    ("phikon.scheduler", "cosine", "o probe usa o mesmo warmup + CosineAnnealingLR das CNNs"),
    ("uni.checkpoint_mode", "max", "o melhor checkpoint é sempre o de métrica máxima"),
    ("uni.freeze", True, "contrato: a UNI v1 é probe congelado, não fine-tune"),
    ("uni.scheduler", "cosine", "o probe usa o mesmo warmup + CosineAnnealingLR das CNNs"),
    ("eval.bootstrap_level", "patient", "o bootstrap reamostra pacientes, não tiles"),
    ("tumor.empty_bag", "restore_qc_all", "saco vazio restaura todos os tiles QC do paciente"),
    ("tumor.keep_empty_normal", True, "alias de empty_bag: o restore vale para qualquer classe"),
    ("family_venn.family_rule", "any", "a família ImageNet é 'qualquer CNN acertou'"),
    ("family_venn.slide_cam", False, "contrato: sem Grad-CAM na WSI inteira"),
    ("family_venn.roi_style", "border", "o overlay na thumb é sempre retângulo de borda"),
    ("background.train", "none", "fundo sintético entra só no teste"),
    ("background.val", "none", "fundo sintético entra só no teste"),
    ("background.test_official", "none", "o teste oficial é sem fundo sintético"),
    ("background.apply", "on_the_fly", "os fundos são aplicados em memória, sem materializar PNG"),
    ("background.mcnemar_level", "patient", "o McNemar é pareado no paciente"),
    ("background.include_black", False, "esta chave não liga o modo; o preto entra por background.test_modes"),
)


CV_ALIASES = {"cross_validation", "cv", "kfold", "oof"}


def assert_protocol_coherent(cfg: Cfg) -> list[str]:
    """Coerências entre chaves que o protocolo de validação cruzada acoplou.

    Estas não são valores fixos, são combinações incoerentes. Ex.: pedir
    validação cruzada e ao mesmo tempo `background.on_folds: false` deixaria a
    etapa 08 medir fundos num split que não existe mais.
    """
    notes: list[str] = []
    sp = cfg.get("splits") or {}
    proto = str(sp.get("protocol") or "cross_validation").strip().lower()
    if proto not in CV_ALIASES:
        return notes
    bg = cfg.get("background") or {}
    if "on_folds" in bg and not bool(bg.get("on_folds")):
        raise ValueError(
            "splits.protocol=cross_validation exige background.on_folds: true — "
            "no protocolo oficial não existe um split de teste único onde aplicar os fundos."
        )
    n_sp = int(sp.get("n_folds") or 5)
    n_mil = int((cfg.get("mil") or {}).get("n_folds") or n_sp)
    if n_mil != n_sp:
        raise ValueError(
            f"mil.n_folds={n_mil} difere de splits.n_folds={n_sp}. O MIL lê o mesmo "
            "folds.csv das CNNs; com números diferentes o OOF do apêndice não seria "
            "comparável com o da tabela oficial."
        )
    for sec in ("cnn", "phikon", "uni"):
        metric = str((cfg.get(sec) or {}).get("checkpoint_metric") or "")
        if metric == "val_f1_tile":
            notes.append(
                f"{sec}.checkpoint_metric=val_f1_tile: a validação cruzada ampliou a val "
                "para ~23 pacientes por fold; val_f1_patient é a métrica-rainha do trabalho."
            )
    return notes


def _dig(cfg: Cfg, dotted: str) -> tuple[bool, Any]:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _same_value(got: Any, want: Any) -> bool:
    if isinstance(want, bool):
        return bool(got) is want
    if isinstance(want, float):
        try:
            return abs(float(got) - want) < 1e-9
        except (TypeError, ValueError):
            return False
    if isinstance(want, int):
        try:
            return int(got) == want
        except (TypeError, ValueError):
            return False
    return str(got).strip().lower() == str(want).strip().lower()


_LOSSES = {"ce", "logit_adjust", "focal"}
_POOLS = {"cls", "cls_mean"}
_AGG_METHODS = {"soft_vote", "topk_entropy", "ptumor_weighted", "topk_ptumor"}
_CALIBRATIONS = {"none", "fold_val", "oof_nested"}
_MIL_ENCODERS = {"phikon", "uni", "phikon_uni"}
_BG_MODES = {"gaussian", "blur"}


def _require_choice(cfg: Cfg, dotted: str, allowed: set[str], checked: list[str]) -> None:
    present, got = _dig(cfg, dotted)
    if not present or got is None:
        return
    checked.append(dotted)
    key = str(got).strip().lower()
    if key not in allowed:
        opts = ", ".join(sorted(allowed))
        raise ValueError(f"{dotted}={got!r} não é suportado. Use um de: {opts}.")


def _require_float_interval(
    cfg: Cfg,
    dotted: str,
    checked: list[str],
    *,
    lo: float,
    hi: float,
    lo_open: bool,
    hi_open: bool,
) -> None:
    present, got = _dig(cfg, dotted)
    if not present or got is None:
        return
    checked.append(dotted)
    try:
        val = float(got)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted}={got!r} precisa ser numérico.") from exc
    above = val > lo if lo_open else val >= lo
    below = val < hi if hi_open else val <= hi
    if not (above and below) or val != val:
        left = "(" if lo_open else "["
        right = ")" if hi_open else "]"
        raise ValueError(f"{dotted}={got!r} fora do intervalo {left}{lo}, {hi}{right}.")


def _require_nonneg_int(cfg: Cfg, dotted: str, checked: list[str], *, minimum: int = 0) -> None:
    present, got = _dig(cfg, dotted)
    if not present or got is None:
        return
    checked.append(dotted)
    if isinstance(got, bool) or not isinstance(got, (int, float)):
        raise ValueError(f"{dotted}={got!r} precisa ser inteiro >= {minimum}.")
    val = int(got)
    if float(got) != float(val) or val < int(minimum):
        raise ValueError(f"{dotted}={got!r} precisa ser inteiro >= {minimum}.")


def _require_positive_float(cfg: Cfg, dotted: str, checked: list[str]) -> None:
    present, got = _dig(cfg, dotted)
    if not present or got is None:
        return
    checked.append(dotted)
    try:
        val = float(got)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted}={got!r} precisa ser numérico.") from exc
    if not (val > 0.0) or val != val:
        raise ValueError(f"{dotted}={got!r} precisa ser > 0.")


def _validate_choices(cfg: Cfg) -> list[str]:
    """Allow-list das chaves que deixaram de ter um único valor fixo."""
    checked: list[str] = []
    for sec in ("cnn", "phikon", "uni", "mil"):
        _require_choice(cfg, f"{sec}.loss", _LOSSES, checked)
    for sec in ("phikon", "uni"):
        _require_choice(cfg, f"{sec}.pool", _POOLS, checked)
        _require_float_interval(cfg, f"{sec}.dropout", checked, lo=0.0, hi=1.0, lo_open=False, hi_open=True)
    _require_choice(cfg, "aggregate.method", _AGG_METHODS, checked)
    _require_choice(cfg, "aggregate.prior_calibration", _CALIBRATIONS, checked)
    _require_choice(cfg, "mil.encoder", _MIL_ENCODERS, checked)
    _require_float_interval(cfg, "aggregate.top_k_percent", checked, lo=0.0, hi=1.0, lo_open=True, hi_open=False)
    _require_float_interval(cfg, "augment.background_p", checked, lo=0.0, hi=1.0, lo_open=False, hi_open=False)
    _require_float_interval(cfg, "mil.embed_dropout", checked, lo=0.0, hi=1.0, lo_open=False, hi_open=True)
    _require_positive_float(cfg, "cnn.logit_adjust_tau", checked)
    _require_positive_float(cfg, "phikon.logit_adjust_tau", checked)
    _require_positive_float(cfg, "uni.logit_adjust_tau", checked)
    _require_positive_float(cfg, "mil.logit_adjust_tau", checked)
    for dotted in (
        "cnn.focal_gamma",
        "phikon.focal_gamma",
        "uni.focal_gamma",
        "mil.focal_gamma",
        "aggregate.temperature",
    ):
        present, got = _dig(cfg, dotted)
        if not present or got is None:
            continue
        checked.append(dotted)
        try:
            val = float(got)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{dotted}={got!r} precisa ser numérico.") from exc
        if val < 0.0 or val != val:
            raise ValueError(f"{dotted}={got!r} precisa ser >= 0.")
    for dotted, minimum in (
        ("cnn.warmup_epochs", 0),
        ("phikon.warmup_epochs", 0),
        ("uni.warmup_epochs", 0),
        ("cnn.soup_k", 1),
        ("phikon.soup_k", 1),
        ("uni.soup_k", 1),
        ("cnn.checkpoint_smooth_window", 1),
        ("phikon.checkpoint_smooth_window", 1),
        ("uni.checkpoint_smooth_window", 1),
        ("cnn.checkpoint_min_epoch", 1),
        ("phikon.checkpoint_min_epoch", 1),
        ("uni.checkpoint_min_epoch", 1),
        ("mil.max_tiles_per_patient_train", 1),
        ("mil.max_tiles_per_patient", 1),
    ):
        _require_nonneg_int(cfg, dotted, checked, minimum=minimum)
    present, override = _dig(cfg, "tumor.threshold_override")
    if present:
        checked.append("tumor.threshold_override")
        if override is not None:
            try:
                thr = float(override)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"tumor.threshold_override={override!r} precisa ser null ou float.") from exc
            if not (0.0 < thr < 1.0):
                raise ValueError(f"tumor.threshold_override={override!r} precisa estar em (0, 1) ou ser null.")
    present, modes = _dig(cfg, "augment.background_modes")
    if present and modes is not None:
        checked.append("augment.background_modes")
        if not isinstance(modes, (list, tuple)) or not modes:
            raise ValueError("augment.background_modes precisa ser uma lista não vazia.")
        bad = [m for m in modes if str(m).strip().lower() not in _BG_MODES]
        if bad:
            raise ValueError(f"augment.background_modes tem modos não suportados: {bad}. Use gaussian e/ou blur.")
    present, models = _dig(cfg, "aggregate.fusion_models")
    if present and models is not None:
        checked.append("aggregate.fusion_models")
        if not isinstance(models, (list, tuple)) or not models:
            raise ValueError("aggregate.fusion_models precisa ser uma lista não vazia.")
    return checked


def assert_supported_config(cfg: Cfg) -> list[str]:
    """Confirma que as chaves de comportamento fixo estão no valor implementado.

    Devolve a lista de chaves verificadas. Levanta ValueError na primeira que
    divergir, com o motivo — a ideia é falhar na etapa 00, não no meio do treino.
    """
    checked: list[str] = []
    for dotted, want, why in FIXED_CONFIG:
        present, got = _dig(cfg, dotted)
        if not present:
            continue
        checked.append(dotted)
        if not _same_value(got, want):
            raise ValueError(
                f"{dotted}={got!r} não é suportado pelo código (implementado: {want!r}). "
                f"Motivo: {why}. Ajuste configs/default.yaml ou implemente a variante."
            )
    checked.extend(_validate_choices(cfg))
    return checked


def _deep_merge(base: Cfg, overlay: Cfg) -> Cfg:
    out = copy.deepcopy(base)
    for key, val in overlay.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_raw_yaml(path: Path | None = None) -> Cfg:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Instale PyYAML: pip install pyyaml") from exc
    src = path or default_yaml_path()
    if not src.is_file():
        raise FileNotFoundError(f"YAML não encontrado: {src}")
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML inválido (raiz não é mapping): {src}")
    return data


def _windows_cpu_name() -> str | None:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=8,
        )
        name = out.strip().splitlines()[0].strip() if out.strip() else None
        return name or None
    except Exception:
        return None


def detect_cpu() -> Cfg:
    info: Cfg = {
        "model": platform.processor() or platform.machine() or "desconhecido",
        "logical_cores": os.cpu_count() or 1,
        "system": platform.system(),
        "release": platform.release(),
        "hostname": platform.node() or "unknown",
        "python": sys.version.split()[0],
    }
    if platform.system() == "Windows":
        name = _windows_cpu_name()
        if name:
            info["model"] = name
    return info


def detect_gpu() -> Cfg:
    info: Cfg = {"available": False, "name": None, "vram_gb": None, "driver": None}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
        )
        line = out.strip().splitlines()[0].strip()
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            info = {
                "available": True,
                "name": parts[0],
                "vram_mb": float(parts[1]),
                "vram_gb": round(float(parts[1]) / 1024.0, 2),
                "driver": parts[2],
            }
    except Exception:
        pass
    return info


def detect_ram() -> Cfg:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
            "percent_used": float(vm.percent),
        }
    except ImportError:
        return {"total_gb": None, "available_gb": None, "percent_used": None}


def detect_machine() -> Cfg:
    cpu = detect_cpu()
    gpu = detect_gpu()
    return {
        "hostname": cpu["hostname"],
        "system": cpu["system"],
        "cpu_model": cpu["model"],
        "logical_cores": cpu["logical_cores"],
        "gpu_name": gpu.get("name"),
        "vram_gb": gpu.get("vram_gb"),
        "cpu": cpu,
        "gpu": gpu,
        "ram": detect_ram(),
    }


def _contains_any(haystack: str, needles: list[str]) -> bool:
    text = haystack.lower()
    return any(str(n).lower() in text for n in needles if n)


def score_profile(name: str, block: Cfg, machine: Cfg) -> int:
    match = block.get("match") or {}
    cpu_ok = _contains_any(str(machine.get("cpu_model") or ""), list(match.get("cpu_contains") or []))
    gpu_ok = _contains_any(str(machine.get("gpu_name") or ""), list(match.get("gpu_contains") or []))
    host = str((block.get("machine") or {}).get("hostname_known") or "")
    host_ok = bool(host) and host.lower() == str(machine.get("hostname") or "").lower()
    score = 0
    if cpu_ok:
        score += 2
    if gpu_ok:
        score += 2
    if host_ok:
        score += 1
    return score


def pick_profile_name(cfg: Cfg, machine: Cfg, override: str | None = None) -> str:
    wanted = override or cfg.get("hardware_profile") or "auto"
    wanted = str(wanted).strip()
    profiles = cfg.get("profiles") or {}
    if wanted != "auto":
        if wanted not in profiles:
            known = ", ".join(profiles) or "(nenhum)"
            raise KeyError(f"Perfil '{wanted}' não existe. Disponíveis: {known}")
        return wanted

    ranked: list[tuple[int, str]] = []
    for name, block in profiles.items():
        if not isinstance(block, dict):
            continue
        ranked.append((score_profile(name, block, machine), name))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    if not ranked or ranked[0][0] <= 0:
        cpu = machine.get("cpu_model")
        gpu = machine.get("gpu_name")
        raise RuntimeError(
            "hardware_profile=auto não casou CPU/GPU. "
            f"Detectado cpu={cpu!r} gpu={gpu!r}. "
            f"Force um de: {', '.join(PROFILE_KEYS)}"
        )
    return ranked[0][1]


def merge_profile(cfg: Cfg, profile_name: str) -> Cfg:
    """Copia o protocolo e aplica só os knobs do perfil (batch, workers, torch)."""
    profiles = cfg.get("profiles") or {}
    block = profiles.get(profile_name)
    if not isinstance(block, dict):
        raise KeyError(f"Perfil '{profile_name}' ausente ou inválido")

    out = copy.deepcopy(cfg)
    for section in _OVERLAY:
        extra = block.get(section)
        if isinstance(extra, dict):
            out[section] = _deep_merge(out.get(section) or {}, extra)

    loader = block.get("dataloader") or {}
    data = out.setdefault("data", {})
    if "num_workers" in loader:
        data["num_workers"] = int(loader["num_workers"])
    for key in ("pin_memory", "persistent_workers", "prefetch_factor"):
        if key in loader:
            data[key] = loader[key]
    hw = out.setdefault("hardware", {})
    hw.update({k: v for k, v in loader.items()})
    if "num_workers" in loader:
        hw["num_workers"] = int(loader["num_workers"])

    torch_cfg = block.get("torch") or {}
    hw["torch"] = copy.deepcopy(torch_cfg)
    if "amp" in torch_cfg:
        data["amp"] = bool(torch_cfg["amp"])

    out["hardware_profile"] = profile_name
    out["_profile_name"] = profile_name
    out["_profile_machine"] = copy.deepcopy(block.get("machine") or {})
    return out


def effective_batches(cfg: Cfg) -> Cfg:
    cnn = cfg.get("cnn") or {}
    micro = dict(cnn.get("batch_size_by_model") or {})
    acc = dict(cnn.get("accumulate_grad_by_model") or {})
    cnn_eff = {name: int(micro[name]) * int(acc.get(name, 1)) for name in micro}
    ph = cfg.get("phikon") or {}
    ph_bs = ph.get("batch_size")
    ph_acc = int(ph.get("accumulate_grad") or 1)
    uni = cfg.get("uni") or {}
    uni_bs = uni.get("batch_size")
    uni_acc = int(uni.get("accumulate_grad") or 1)
    return {
        "cnn_micro": micro,
        "cnn_accumulate": acc,
        "cnn_effective": cnn_eff,
        "phikon_micro": ph_bs,
        "phikon_accumulate": ph_acc,
        "phikon_effective": (int(ph_bs) * ph_acc) if ph_bs is not None else None,
        "uni_micro": uni_bs,
        "uni_accumulate": uni_acc,
        "uni_effective": (int(uni_bs) * uni_acc) if uni_bs is not None else None,
    }


def apply_seed(cfg: Cfg) -> int:
    seed = int(cfg.get("seed") or 42)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def apply_torch_runtime(cfg: Cfg) -> Cfg:
    """Aplica AMP/TF32/cudnn do perfil. No-op se torch não estiver instalado."""
    report: Cfg = {"applied": False, "reason": None}
    try:
        import torch
    except ImportError:
        report["reason"] = "torch não instalado"
        return report

    tcfg = ((cfg.get("hardware") or {}).get("torch")) or {}
    report["applied"] = True
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        report["device_name"] = torch.cuda.get_device_name(0)

    det = bool(tcfg.get("deterministic", False))
    if hasattr(torch, "backends"):
        torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", True)) and not det
        torch.backends.cudnn.deterministic = det
        allow_tf32 = bool(tcfg.get("cudnn_allow_tf32", False))
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = bool(tcfg.get("tf32", False))
    precision = tcfg.get("matmul_precision")
    if precision and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(str(precision))
    report["torch"] = tcfg
    return report


def save_hardware_profile(cfg: Cfg, machine: Cfg) -> Path:
    dest = resolve(cfg, "hardware_profile_json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ok": True,
        "profile_name": cfg.get("_profile_name"),
        "machine_yaml": cfg.get("_profile_machine"),
        "machine_detected": {
            "hostname": machine.get("hostname"),
            "system": machine.get("system"),
            "cpu_model": machine.get("cpu_model"),
            "logical_cores": machine.get("logical_cores"),
            "gpu_name": machine.get("gpu_name"),
            "vram_gb": machine.get("vram_gb"),
        },
        "cpu": machine.get("cpu"),
        "gpu": machine.get("gpu"),
        "ram": machine.get("ram"),
        "dataloader": {
            "num_workers": (cfg.get("data") or {}).get("num_workers"),
            "pin_memory": (cfg.get("data") or {}).get("pin_memory"),
            "persistent_workers": (cfg.get("data") or {}).get("persistent_workers"),
            "prefetch_factor": (cfg.get("data") or {}).get("prefetch_factor"),
        },
        "batches": effective_batches(cfg),
        "torch": ((cfg.get("hardware") or {}).get("torch")) or {},
    }
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def load_cfg(
    *,
    yaml_path: Path | None = None,
    profile: str | None = None,
    apply_runtime: bool = False,
    persist: bool = False,
) -> Cfg:
    """Lê o YAML, escolhe o perfil e devolve o cfg mesclado.

    apply_runtime=True  → seed + flags torch
    persist=True        → grava results/hardware_profile.json
    """
    raw = load_raw_yaml(yaml_path)
    machine = detect_machine()
    name = pick_profile_name(raw, machine, override=profile)
    cfg = merge_profile(raw, name)
    cfg["_machine"] = machine
    cfg["_caches"] = apply_project_caches(cfg)
    apply_seed(cfg)
    if apply_runtime:
        cfg["_torch_runtime"] = apply_torch_runtime(cfg)
    if persist:
        cfg["_hardware_profile_path"] = str(save_hardware_profile(cfg, machine))
    return cfg


def run_config(cfg: Cfg | None = None, *, profile: str | None = None) -> Cfg:
    """Etapa 00: detecta máquina, aplica perfil, grava hardware_profile.json."""
    with progress(total=2, desc="00 — config e hardware") as pbar:
        if cfg is None:
            cfg = load_cfg(profile=profile, apply_runtime=True, persist=True)
        else:
            apply_seed(cfg)
            cfg["_caches"] = apply_project_caches(cfg)
            cfg["_torch_runtime"] = apply_torch_runtime(cfg)
            cfg["_hardware_profile_path"] = str(save_hardware_profile(cfg, cfg.get("_machine") or detect_machine()))
        pbar.update(1)
        # Falha aqui, e não a meio do treino, se o YAML pedir algo que o código não faz.
        fixed_checked = assert_supported_config(cfg)
        avisos = assert_protocol_coherent(cfg)
        for msg in avisos:
            print(f"[00] AVISO: {msg}")
        batches = effective_batches(cfg)
        result = {
            "ok": True,
            "status": "ok",
            "stage": "00",
            "protocol": str((cfg.get("splits") or {}).get("protocol") or "cross_validation"),
            "protocol_warnings": avisos,
            "fixed_keys_checked": len(fixed_checked),
            "profile": cfg.get("_profile_name"),
            "label": (cfg.get("_profile_machine") or {}).get("label"),
            "detected_cpu": (cfg.get("_machine") or {}).get("cpu_model"),
            "detected_gpu": (cfg.get("_machine") or {}).get("gpu_name"),
            "num_workers": (cfg.get("data") or {}).get("num_workers"),
            "qc_max_workers": (cfg.get("qc") or {}).get("max_workers"),
            "batches": batches,
            "out": cfg.get("_hardware_profile_path"),
            "torch_runtime": cfg.get("_torch_runtime"),
            "caches": cfg.get("_caches"),
        }
        pbar.update(1)
        return result


# Desvia o cache HF/Torch para results/ neste disco, antes de qualquer download.
apply_project_caches()
