"""Decisões travadas do artigo e as conferências que cada etapa exige.

O YAML é a fonte que o notebook mostra. Este módulo é a segunda cópia:
se os dois divergirem, o arranque aborta. Nenhuma métrica de teste entra aqui.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from lib.common import project_root

Cfg = dict[str, Any]

CLASS_NAMES: tuple[str, ...] = (
    "BRCA.Basal",
    "BRCA.Her2",
    "BRCA.LumA",
    "BRCA.LumB",
    "BRCA.Normal",
)
SHORT_NAMES: tuple[str, ...] = ("Basal", "Her2", "LumA", "LumB", "Normal")

PRIMARY_MODELS: tuple[str, ...] = (
    "phikon_logreg",
    "phikon_mlp",
    "phikon_abmil",
    "uni_logreg",
    "uni_mlp",
    "uni_abmil",
    "resnet50_finetune",
    "resnet50_frozen_head",
)

PRIMARY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("phikon_abmil", "phikon_logreg"),
    ("phikon_abmil", "phikon_mlp"),
    ("uni_abmil", "uni_logreg"),
    ("uni_abmil", "uni_mlp"),
    ("phikon_abmil", "resnet50_finetune"),
    ("uni_abmil", "resnet50_finetune"),
    ("phikon_abmil", "uni_abmil"),
)

ROBUSTNESS_MODELS: tuple[str, ...] = (
    "phikon_abmil",
    "uni_abmil",
    "phikon_logreg",
    "resnet50_finetune",
)
ROBUSTNESS_MODES: tuple[str, ...] = ("gaussian", "blur", "black")

BANNED_TRAIN_LOG = ("f1", "acuracia", "accuracy", "mcc", "teste", "test_")

PUBLIC_ALLOW: tuple[str, ...] = (
    "config.yaml",
    "env.json",
    "qc_summary.json",
    "splits.json",
    "limitacoes.json",
    "checklist.json",
    "metricas.csv",
    "tabela_artigo.csv",
    "robustez.csv",
    "permutacao.csv",
    "sensibilidade.csv",
    "por_sitio.csv",
)


class ProtocolError(AssertionError):
    """Falha de uma conferência do protocolo. O notebook deve parar aqui."""


def artigo_yaml_path() -> Path:
    return project_root() / "configs" / "artigo.yaml"


def load_artigo_cfg(path: Path | None = None) -> Cfg:
    src = Path(path) if path is not None else artigo_yaml_path()
    with src.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ProtocolError(f"YAML inválido: {src}")
    cfg["_yaml_path"] = str(src)
    cfg["_project_root"] = str(project_root())
    return cfg


def _get(cfg: Cfg, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ProtocolError(f"falta a chave travada {dotted}")
        cur = cur[part]
    return cur


def _same(got: Any, want: Any) -> bool:
    if isinstance(want, float):
        try:
            return math.isclose(float(got), want, rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    if isinstance(want, list):
        return list(got) == list(want)
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            return False
        return all(_same(got[k], want[k]) for k in want)
    return got == want


def locked_checks() -> list[tuple[str, Any]]:
    """Segunda cópia das decisões. A ordem é a ordem do artigo."""
    return [
        ("protocol_id", "artigo_pam50_abmil_v1"),
        ("locked_on", "2026-11-22"),
        ("universe.name", "qc_tissue"),
        ("universe.min_tissue_fraction", 0.80),
        ("universe.tumor_filter", False),
        ("universe.expected_patients", 190),
        ("universe.expected_tiles", 382436),
        (
            "universe.expected_patients_by_class",
            {"BRCA.Basal": 38, "BRCA.Her2": 12, "BRCA.LumA": 91, "BRCA.LumB": 30, "BRCA.Normal": 19},
        ),
        (
            "universe.expected_tiles_by_class",
            {
                "BRCA.Basal": 72923,
                "BRCA.Her2": 27212,
                "BRCA.LumA": 185302,
                "BRCA.LumB": 64085,
                "BRCA.Normal": 32914,
            },
        ),
        ("universe.expected_patients_by_site", {"A2": 100, "E2": 90}),
        ("classes.names", list(CLASS_NAMES)),
        ("metric.primary", "f1_macro_patient"),
        ("metric.vote_cnn", "mean_tile_softmax"),
        ("metric.vote_bag", "bag_softmax"),
        ("metric.majority_reference", "BRCA.LumA"),
        ("splits.outer_folds", 5),
        ("splits.inner_folds", 3),
        ("splits.seeds", [42, 46, 47]),
        ("splits.stratify", "pam50_site"),
        ("splits.allow_fallback_on_full_cohort", False),
        ("splits.group", "patient_id"),
        ("selection.criterion", "inner_val_loss"),
        ("selection.val_loss_bag", "unweighted_patient_ce"),
        ("selection.log_columns", ["epoch", "train_loss", "val_loss"]),
        ("selection.forbid_test_metric_in_train", True),
        ("aggregators.l2_normalize_tiles", True),
        ("aggregators.imbalance", "class_weights"),
        ("aggregators.oversample", False),
        ("aggregators.max_epochs", 40),
        ("aggregators.patience", 8),
        ("aggregators.init_seeds_hp", 1),
        ("aggregators.init_seeds_refit", 5),
        ("aggregators.dtype", "float32"),
        ("aggregators.logreg.uses_all_tiles", True),
        ("aggregators.logreg.C", [0.01, 0.1, 1.0, 10.0, 100.0]),
        ("aggregators.mlp.uses_all_tiles", True),
        ("aggregators.mlp.hidden", [128, 256]),
        ("aggregators.mlp.lr", [0.001, 0.0003]),
        ("aggregators.mlp.weight_decay", [0.0001]),
        ("aggregators.mlp.dropout", 0.25),
        ("aggregators.abmil.attention", "gated"),
        ("aggregators.abmil.attn_dim", 128),
        ("aggregators.abmil.dropout", 0.25),
        ("aggregators.abmil.max_tiles_train", 512),
        ("aggregators.abmil.infer_tiles", "all"),
        ("aggregators.abmil.lr", [0.0001, 0.0005]),
        ("aggregators.abmil.weight_decay", [0.0001, 0.001]),
        ("cnn.arch", "resnet50"),
        ("cnn.weights", "IMAGENET1K_V2"),
        ("cnn.head", "linear"),
        ("cnn.modes", ["finetune", "frozen_head"]),
        ("cnn.effective_batch", 16),
        ("cnn.imbalance", "patient_balanced_sampler"),
        ("cnn.class_weighted_loss", False),
        ("cnn.max_epochs", 40),
        ("cnn.refit_checkpoint", "final_epoch"),
        ("cnn.lr.finetune", 5.0e-5),
        ("cnn.lr.frozen_head", 1.0e-3),
        ("cnn.weight_decay", 0.03),
        ("background.noise_mean", 128.0),
        ("background.noise_std", 40.0),
        ("background.blur_radius", 12.0),
        ("background.luma_threshold", 207),
        ("background.modes", ["none", "gaussian", "blur", "black"]),
        ("statistics.bootstrap_n", 10000),
        ("statistics.permutation_n", 1000),
        ("statistics.permutation_reuses_features", True),
        ("statistics.permutation_resplits", True),
        ("statistics.permutation_scores_permuted_labels", True),
        ("statistics.permutation_includes_cnn", False),
        ("contrasts.primary", [list(p) for p in PRIMARY_CONTRASTS]),
        ("contrasts.robustness_models", list(ROBUSTNESS_MODELS)),
        ("contrasts.robustness_modes", list(ROBUSTNESS_MODES)),
        ("extractors.primary", ["phikon", "uni"]),
        ("extractors.phikon.dim", 768),
        ("extractors.uni.dim", 1024),
        ("extractors.phikon_v2.enabled", False),
        ("features.augment", False),
        ("features.dtype", "float16"),
        ("features.token", "cls"),
        ("features.transform.mean", [0.485, 0.456, 0.406]),
        ("features.transform.std", [0.229, 0.224, 0.225]),
        ("sensitivity.retune_threshold", False),
        ("sensitivity.empty_bag", "exclude"),
        ("sensitivity.reuse_primary_hyperparams", True),
        ("sensitivity.expected_youden_rounded_3dp", 0.923),
        ("publication.redistribute_weights", False),
        ("publication.redistribute_features", False),
        ("publication.redistribute_tiles", False),
        ("publication.public_allow", list(PUBLIC_ALLOW)),
    ]


def assert_locked(cfg: Cfg) -> None:
    for dotted, want in locked_checks():
        got = _get(cfg, dotted)
        if not _same(got, want):
            raise ProtocolError(f"{dotted} mudou: está {got!r}, o protocolo trava {want!r}")
    _assert_model_ids(cfg)
    _assert_grids(cfg)


def _assert_model_ids(cfg: Cfg) -> None:
    named = set(PRIMARY_MODELS)
    for pair in _get(cfg, "contrasts.primary"):
        if list(pair) not in [list(p) for p in PRIMARY_CONTRASTS]:
            raise ProtocolError(f"contraste fora da família travada: {pair}")
        for model in pair:
            if model not in named:
                raise ProtocolError(f"contraste cita modelo desconhecido: {model}")
    if "resnet50_frozen_head" in {m for pair in PRIMARY_CONTRASTS for m in pair}:
        raise ProtocolError("a cabeça congelada é braço descritivo e não entra no Holm")


def _assert_grids(cfg: Cfg) -> None:
    if len(logreg_grid(cfg)) != 5:
        raise ProtocolError("a grelha da regressão logística deixou de ter 5 valores de C")
    if len(mlp_grid(cfg)) != 4:
        raise ProtocolError("a grelha do MLP deixou de ter 4 pontos")
    if len(abmil_grid(cfg)) != 4:
        raise ProtocolError("a grelha do ABMIL deixou de ter 4 pontos")


def logreg_grid(cfg: Cfg) -> list[dict[str, Any]]:
    return [{"C": float(c)} for c in cfg["aggregators"]["logreg"]["C"]]


def mlp_grid(cfg: Cfg) -> list[dict[str, Any]]:
    block = cfg["aggregators"]["mlp"]
    return [
        {
            "hidden": int(h),
            "lr": float(lr),
            "weight_decay": float(wd),
            "dropout": float(block["dropout"]),
        }
        for h in block["hidden"]
        for lr in block["lr"]
        for wd in block["weight_decay"]
    ]


def abmil_grid(cfg: Cfg) -> list[dict[str, Any]]:
    block = cfg["aggregators"]["abmil"]
    return [
        {
            "lr": float(lr),
            "weight_decay": float(wd),
            "dropout": float(block["dropout"]),
            "attn_dim": int(block["attn_dim"]),
        }
        for lr in block["lr"]
        for wd in block["weight_decay"]
    ]


def scientific_payload(cfg: Cfg) -> dict[str, Any]:
    drop = {"runtime", "paths", "_yaml_path", "_project_root"}
    return {k: v for k, v in cfg.items() if k not in drop}


def scientific_hash(cfg: Cfg) -> str:
    raw = json.dumps(scientific_payload(cfg), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def class_index(name: str) -> int:
    try:
        return CLASS_NAMES.index(str(name))
    except ValueError as exc:
        raise ProtocolError(f"classe PAM50 desconhecida: {name}") from exc


def assert_label_matches_index(name: str, index: int) -> None:
    if class_index(name) != int(index):
        raise ProtocolError(f"{name} não corresponde ao índice {index}")


def round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def first_min_index(scores: Sequence[float]) -> int:
    if len(scores) == 0:
        raise ProtocolError("grelha vazia")
    best = min(scores)
    for i, score in enumerate(scores):
        if score == best or (isinstance(score, float) and math.isclose(score, best, rel_tol=0.0, abs_tol=0.0)):
            return i
    return int(min(range(len(scores)), key=lambda i: scores[i]))


def safe_log(message: str) -> None:
    low = str(message).lower()
    for token in BANNED_TRAIN_LOG:
        if token in low:
            raise ProtocolError(f"log de treino proibido ({token}): {message}")
    print(message, flush=True)


def assert_history_columns(columns: Iterable[str]) -> None:
    got = list(columns)
    if got != ["epoch", "train_loss", "val_loss"]:
        raise ProtocolError(f"histórico de treino com colunas {got}")


def assert_no_test_keys(record: Any, *, where: str) -> None:
    banned = ("test_f1", "f1_test", "teste_f1", "val_f1", "f1_macro", "accuracy")
    found: list[str] = []

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                low = str(key).lower()
                if any(token in low for token in banned):
                    found.append(name)
                walk(value, name)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{prefix}[{i}]")

    walk(record, "")
    if found:
        raise ProtocolError(f"{where} guarda métrica que não pode entrar na seleção: {found[:6]}")


def assert_disjoint_patients(train_ids: Iterable[str], test_ids: Iterable[str], *, where: str) -> None:
    train = {str(x) for x in train_ids}
    test = {str(x) for x in test_ids}
    both = sorted(train & test)
    if both:
        raise ProtocolError(f"{where}: paciente em treino e teste ({both[:8]})")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return json_safe(obj.tolist())
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
    except ImportError:
        pass
    return obj


def permutation_output_name(n: int, *, exploratory: bool) -> str:
    n = int(n)
    if exploratory or n < 1000:
        if n >= 1000 and not exploratory:
            raise ProtocolError("estado de permutação inconsistente")
        if not exploratory:
            raise ProtocolError(
                "o teste de permutação primário exige 1000 embaralhamentos; "
                "uma corrida mais curta tem de ser gravada como exploratória"
            )
        return "permutacao_exploratoria.csv"
    return "permutacao.csv"


def public_export_blockers(names: Iterable[str]) -> list[str]:
    allowed = set(PUBLIC_ALLOW)
    blocked = []
    for name in names:
        base = Path(str(name)).name
        if base not in allowed:
            blocked.append(str(name))
    return blocked


def limitations() -> list[dict[str, str]]:
    return [
        {
            "id": "n_pequeno",
            "texto": "São 190 pacientes. Her2 tem 12 e Normal tem 19. O F1 dessas classes não é uma estimativa estável.",
        },
        {
            "id": "sem_validacao_externa",
            "texto": "Não há coorte externa. Um resultado favorável neste tamanho de amostra não fecha a conclusão.",
        },
        {
            "id": "phikon_viu_tcga",
            "texto": "O Phikon foi pré-treinado em tiles do TCGA. A comparação com o UNI, treinado fora do TCGA, não é um teste externo limpo para o Phikon.",
        },
        {
            "id": "phikon_v2_fora",
            "texto": "O Phikon-v2 fica de fora da pergunta principal: viu o TCGA no pré-treino e as fontes da licença não coincidem.",
        },
        {
            "id": "atencao_nao_e_evidencia",
            "texto": "O mapa de atenção é ilustração até haver revisão cega por um patologista.",
        },
        {
            "id": "licenca_uni",
            "texto": "O UNI v1 é CC-BY-NC-ND 4.0. Os termos adicionais tratam modelo treinado na saída do UNI como derivado e proíbem redistribuir os pesos.",
        },
        {
            "id": "resultado_negativo",
            "texto": "Empate ou derrota do ABMIL perante o probe linear é um resultado publicável com este desenho.",
        },
    ]


def checklist() -> list[dict[str, str]]:
    covered = "coberto_pelo_codigo"
    pending = "pendente_humano"
    return [
        {"item": "desfecho e métrica primária definidos antes do resultado", "estado": covered},
        {"item": "seleção de hiperparâmetros e de época só na validação interna", "estado": covered},
        {"item": "o mesmo paciente não entra em dois testes da mesma repetição", "estado": covered},
        {"item": "normalização ajustada só no treino do fold", "estado": covered},
        {"item": "universo principal sem filtro tumoral", "estado": covered},
        {"item": "filtro tumoral isolado como sensibilidade, sem reescolher limiar", "estado": covered},
        {"item": "intervalo bootstrap e Holm nas comparações pré-especificadas", "estado": covered},
        {"item": "teste de permutação com o pipeline reexecutado", "estado": covered},
        {"item": "instabilidade de Her2 e Normal escrita no relatório", "estado": covered},
        {"item": "revisão cega do mapa de atenção por patologista", "estado": pending},
        {"item": "validação externa", "estado": pending},
        {"item": "leitura integral da licença gated do UNI e do PDF da Owkin", "estado": pending},
        {"item": "DOI do código (Zenodo ou equivalente)", "estado": pending},
    ]
