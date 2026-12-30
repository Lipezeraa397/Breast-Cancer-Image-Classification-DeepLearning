"""Etapa 02 — split hold-out e folds por paciente (estratificado PAM50 × sítio)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from lib.common import progress, project_root, resolve

Cfg = dict[str, Any]


class SplitLeakError(AssertionError):
    pass


class StratificationError(AssertionError):
    """Val de um fold não conseguiu representar todas as classes presentes no treino."""


# -----------------------------------------------------------------------------
# Protocolo oficial: validação cruzada
# -----------------------------------------------------------------------------
# Decisão de 6/set (item 5, opção B). O hold-out 70/15/15 deixou de ser o
# protocolo oficial e passou a ser artefacto de comparação com a pipeline A2E2.
#
# Motivo: a coorte tem 13 pacientes Her2. Um hold-out que reserve 15% para
# teste deixa 3 deles no teste — e um F1 de classe calculado sobre 3 casos é
# ruído, não estimativa. Com 5-fold sobre os 192 pacientes, cada paciente é
# predito exatamente uma vez fora da amostra, e o F1-macro out-of-fold é
# calculado sobre os 192, com os 13 Her2 todos contribuindo. É a diferença
# entre um número defensável e um número que não se sustenta na defesa.
#
# O custo é 5× o tempo de treino. O ganho colateral é que a validação de cada
# fold cresce de 25 para ~23 pacientes por fold *sobre um pool maior*, o que
# viabilizou trocar o checkpoint para `val_f1_patient` (item 3).
# -----------------------------------------------------------------------------

PROTOCOL_CV = "cross_validation"
PROTOCOL_HOLDOUT = "holdout"


def split_protocol(cfg: Cfg) -> str:
    """Lê `splits.protocol`. Default = validação cruzada (protocolo oficial)."""
    raw = str(((cfg.get("splits") or {}).get("protocol") or PROTOCOL_CV)).strip().lower()
    if raw in {PROTOCOL_CV, "cv", "kfold", "oof"}:
        return PROTOCOL_CV
    if raw in {PROTOCOL_HOLDOUT, "hold-out", "holdout_70_15_15"}:
        return PROTOCOL_HOLDOUT
    raise ValueError(f"splits.protocol inválido: {raw!r} (use cross_validation ou holdout).")


def assert_patient_exclusive_splits(df: pd.DataFrame, *, split_col: str = "split") -> None:
    groups: dict[str, set[str]] = {}
    for spl, g in df.groupby(df[split_col].astype(str).str.lower()):
        groups[str(spl)] = set(g["patient_id"].astype(str))
    keys = list(groups)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            inter = groups[a] & groups[b]
            if inter:
                raise SplitLeakError(
                    f"patient_id cruza splits {a!r} e {b!r}: {sorted(inter)[:8]}"
                )


def _use_site(stratify_by: str, columns) -> bool:
    return str(stratify_by).lower() in {"pam50_site", "site_pam50", "label_site"} and "site" in columns


def _strata(uniq: pd.DataFrame, stratify_by: str, *, y_col: str, id_col: str) -> dict[tuple, list[str]]:
    """Agrupa pacientes por (PAM50) ou (PAM50, sítio), conforme `stratify_by`."""
    use_site = _use_site(stratify_by, uniq.columns)
    by_key: dict[tuple, list[str]] = defaultdict(list)
    for _, row in uniq.iterrows():
        key = (int(row[y_col]), str(row["site"])) if use_site else (int(row[y_col]),)
        by_key[key].append(str(row[id_col]))
    return {k: sorted(v) for k, v in by_key.items()}


def _stratified_pick(by_key: dict[tuple, list[str]], frac: float, rng: random.Random) -> set[str]:
    """Sorteia `frac` de cada estrato, nunca esvaziando o estrato de origem.

    Não uso `StratifiedShuffleSplit` aqui de propósito: ele levanta quando um
    estrato tem menos de 2 membros — e com 13 pacientes Her2 divididos por 2
    sítios isso acontece. A versão anterior engolia essa exceção num
    `except: pass` e o fold ficava **sem validação nenhuma**, em silêncio.
    """
    picked: set[str] = set()
    for key in sorted(by_key, key=lambda k: tuple(str(x) for x in k)):
        pool = list(by_key[key])
        n = len(pool)
        if n < 2:
            continue  # estrato de 1 fica no treino; tirá-lo esvaziaria a classe
        rng.shuffle(pool)
        k = int(round(n * float(frac)))
        k = max(1, min(k, n - 1))  # ao menos 1 na val, ao menos 1 no treino
        picked.update(pool[:k])
    return picked


def assert_val_is_stratified(
    train_pool: pd.DataFrame, val_ids: set[str], *, fold: int, y_col: str, id_col: str
) -> None:
    """Toda classe presente no pool de treino tem de aparecer na validação.

    Pedido do orientador. Sem isto, uma classe rara pode ficar ausente da val
    de um fold, e o `best.pt` desse fold passa a ser escolhido por uma métrica
    que ignora a classe — exatamente o que queremos evitar em Her2 e Normal.
    """
    if not val_ids:
        raise StratificationError(f"fold {fold}: validação vazia — split inutilizável.")
    pool_classes = set(train_pool[y_col].astype(int).unique().tolist())
    val_classes = set(
        train_pool.loc[train_pool[id_col].astype(str).isin(val_ids), y_col].astype(int).unique().tolist()
    )
    missing = sorted(pool_classes - val_classes)
    if missing:
        singles = [
            int(c)
            for c in missing
            if int((train_pool[y_col].astype(int) == int(c)).sum()) < 2
        ]
        raise StratificationError(
            f"fold {fold}: classes {missing} ausentes da validação "
            f"(dessas, {singles} têm < 2 pacientes no treino do fold). "
            "Reduza splits.n_folds ou estratifique só por PAM50 (splits.stratify_by: pam50)."
        )


def make_folds_table(
    patients: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
    val_frac_of_train: float = 0.15,
    stratify_by: str = "pam50_site",
    y_col: str = "label_idx",
    id_col: str = "patient_id",
) -> pd.DataFrame:
    """5-fold estratificado por paciente, com validação estratificada dentro do fold.

    Cada paciente aparece como `test` em exatamente um fold — é isso que torna
    a concatenação das predições de teste uma estimativa out-of-fold legítima.
    """
    uniq = patients.drop_duplicates(id_col).copy()
    uniq[y_col] = uniq[y_col].astype(int)
    x = uniq[id_col].astype(str).to_numpy()
    y = uniq[y_col].to_numpy()
    per_class = uniq[y_col].value_counts()
    if int(per_class.min()) < int(n_splits):
        rarest = int(per_class.idxmin())
        raise StratificationError(
            f"n_folds={n_splits} mas a classe {rarest} tem só {int(per_class.min())} pacientes: "
            "não dá para estratificar o teste. Reduza splits.n_folds."
        )
    sgkf = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    rows: list[dict] = []
    for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(x, y, x)):
        pool = uniq.iloc[tr_idx].copy()
        test_ids = set(x[te_idx])
        rng = random.Random(int(seed) + 1000 * int(fold_i))
        val_ids = _stratified_pick(
            _strata(pool, stratify_by, y_col=y_col, id_col=id_col),
            float(val_frac_of_train),
            rng,
        )
        assert_val_is_stratified(pool, val_ids, fold=fold_i, y_col=y_col, id_col=id_col)
        train_ids = set(pool[id_col].astype(str)) - val_ids
        for role, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
            for pid in sorted(ids):
                rows.append({"patient_id": pid, "fold": int(fold_i), "role": role})
    out = pd.DataFrame(rows)
    for fold_i in sorted(out["fold"].unique()):
        sub = out.loc[out["fold"] == fold_i].copy()
        sub["split"] = sub["role"]
        assert_patient_exclusive_splits(sub)
    return out


def assert_folds_cover_all_patients(folds: pd.DataFrame, expected_ids) -> None:
    """Cada paciente é `test` em exatamente um fold — pré-requisito do OOF.

    Sem esta garantia, concatenar as predições de teste dos folds produziria
    pacientes repetidos ou ausentes, e o F1 out-of-fold não seria interpretável.
    """
    want = {str(p) for p in expected_ids}
    test = folds.loc[folds["role"].astype(str).str.lower() == "test", "patient_id"].astype(str)
    counts = test.value_counts()
    twice = sorted(counts[counts > 1].index.tolist())
    if twice:
        raise SplitLeakError(f"pacientes em teste de mais de um fold: {twice[:8]}")
    got = set(counts.index.tolist())
    missing = sorted(want - got)
    if missing:
        raise SplitLeakError(
            f"{len(missing)} pacientes nunca aparecem no teste de nenhum fold "
            f"(ex. {missing[:8]}) — o OOF não cobriria a coorte."
        )
    extra = sorted(got - want)
    if extra:
        raise SplitLeakError(f"folds citam pacientes fora do universo QC: {extra[:8]}")


def folds_class_table(folds: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """fold × papel × PAM50 → nº de pacientes. É a tabela que vai ao escrito."""
    cols = [c for c in ("patient_id", "label", "label_idx", "site") if c in patients.columns]
    p = patients.loc[:, cols].drop_duplicates("patient_id").copy()
    m = folds.merge(p, on="patient_id", how="left")
    lab = "label" if "label" in m.columns else "label_idx"
    return (
        m.groupby(["fold", "role", lab], dropna=False)
        .agg(n_patients=("patient_id", "nunique"))
        .reset_index()
        .sort_values(["fold", "role", lab])
    )


def load_folds(cfg: Cfg) -> pd.DataFrame:
    p = resolve(cfg, "results") / "manifests" / "folds.csv"
    if not p.is_file():
        p = project_root() / "results" / "manifests" / "folds.csv"
    if not p.is_file():
        raise FileNotFoundError(f"folds.csv ausente: {p}. Rode o notebook 02.")
    return pd.read_csv(p)


def n_folds_available(folds: pd.DataFrame) -> int:
    return int(pd.to_numeric(folds["fold"], errors="coerce").dropna().nunique())


def assign_holdout_splits(
    patients: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    id_col: str = "patient_id",
    y_col: str = "label_idx",
    stratify_by: str = "pam50",
    site_col: str = "site",
) -> pd.DataFrame:
    uniq = patients.drop_duplicates(id_col).copy()
    rng = random.Random(int(seed))
    use_site = (
        str(stratify_by).lower() in {"pam50_site", "site_pam50", "label_site"}
        and site_col in uniq.columns
    )
    by_key: dict[tuple, list[str]] = defaultdict(list)
    for _, row in uniq.iterrows():
        pid = str(row[id_col])
        lab = int(row[y_col])
        key: tuple
        if use_site:
            key = (lab, str(row[site_col]))
        else:
            key = (lab,)
        by_key[key].append(pid)

    train_pat: set[str] = set()
    val_pat: set[str] = set()
    test_pat: set[str] = set()
    for _key, pats in sorted(by_key.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rng.shuffle(pats)
        n = len(pats)
        if n == 1:
            train_pat.add(pats[0])
            continue
        if n == 2:
            train_pat.add(pats[0])
            test_pat.add(pats[1])
            continue
        n_train = max(1, int(n * float(train_frac)))
        n_val = max(1, int(n * float(val_frac)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_pat.update(pats[:n_train])
        val_pat.update(pats[n_train : n_train + n_val])
        test_pat.update(pats[n_train + n_val :])

    mapping = {pid: "train" for pid in train_pat}
    mapping.update({pid: "val" for pid in val_pat})
    mapping.update({pid: "test" for pid in test_pat})
    out = uniq[[id_col]].copy()
    out["split"] = out[id_col].astype(str).map(mapping)
    if out["split"].isna().any():
        raise SplitLeakError("paciente sem split")
    chk = out.rename(columns={id_col: "patient_id"}) if id_col != "patient_id" else out
    assert_patient_exclusive_splits(chk)
    return out


def apply_holdout(df_tiles: pd.DataFrame, holdout: pd.DataFrame, id_col: str = "patient_id") -> pd.DataFrame:
    cols = [id_col, "split"]
    out = df_tiles.drop(columns=["split"], errors="ignore").merge(holdout[cols], on=id_col, how="inner")
    assert_patient_exclusive_splits(out)
    return out


def apply_fold(df_tiles: pd.DataFrame, folds: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Reescreve a coluna `split` dos tiles com os papéis do fold pedido.

    Descarta qualquer `split` pré-existente (o manifesto tumoral carrega o do
    hold-out) para não deixar duas verdades na mesma tabela.
    """
    m = folds.loc[folds["fold"].astype(int) == int(fold), ["patient_id", "role"]].copy()
    if m.empty:
        raise ValueError(f"fold {fold} não existe em folds.csv")
    m["patient_id"] = m["patient_id"].astype(str)
    base = df_tiles.drop(columns=["split", "role", "fold"], errors="ignore").copy()
    base["patient_id"] = base["patient_id"].astype(str)
    out = base.merge(m, on="patient_id", how="inner")
    out["split"] = out["role"].astype(str).str.lower()
    out["fold"] = int(fold)
    assert_patient_exclusive_splits(out)
    return out


def _patients_from_qc(qc: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("patient_id", "label", "label_idx", "site") if c in qc.columns]
    uniq = qc.loc[:, cols].drop_duplicates("patient_id").copy()
    if "label_idx" not in uniq.columns:
        raise KeyError("QC sem label_idx — rode o notebook 01.")
    uniq["label_idx"] = uniq["label_idx"].astype(int)
    if "site" not in uniq.columns:
        uniq["site"] = uniq["patient_id"].astype(str).str.split("-").str[1]
    return uniq


def _counts(tiles: pd.DataFrame) -> pd.DataFrame:
    g = (
        tiles.groupby(["split", "site", "label"], dropna=False)
        .agg(n_tiles=("path", "size"), n_patients=("patient_id", "nunique"))
        .reset_index()
        .sort_values(["split", "site", "label"])
    )
    return g


def _a2e2_holdout_path() -> Path:
    return (
        project_root().parent
        / "Pipeline - Definitva"
        / "Pipeline A2E2"
        / "results"
        / "manifests"
        / "tiles_manifest_qc.csv"
    )


def compare_to_a2e2(holdout: pd.DataFrame) -> dict[str, Any]:
    src = _a2e2_holdout_path()
    out: dict[str, Any] = {"path": str(src), "available": src.is_file(), "match": None}
    if not src.is_file():
        return out
    old = pd.read_csv(src, usecols=["patient_id", "split"]).drop_duplicates("patient_id")
    old["patient_id"] = old["patient_id"].astype(str)
    old["split"] = old["split"].astype(str).str.lower()
    cur = holdout[["patient_id", "split"]].drop_duplicates("patient_id").copy()
    cur["patient_id"] = cur["patient_id"].astype(str)
    cur["split"] = cur["split"].astype(str).str.lower()
    merged = cur.merge(old, on="patient_id", how="outer", suffixes=("_new", "_a2e2"))
    n = int(len(merged))
    same = int((merged["split_new"] == merged["split_a2e2"]).sum())
    miss = merged.loc[merged["split_new"].isna() | merged["split_a2e2"].isna()]
    diffs = merged.loc[merged["split_new"].notna() & merged["split_a2e2"].notna() & (merged["split_new"] != merged["split_a2e2"])]
    out.update(
        {
            "n_patients_compared": n,
            "n_same": same,
            "n_missing": int(len(miss)),
            "n_diff": int(len(diffs)),
            "match": bool(len(miss) == 0 and len(diffs) == 0 and n > 0),
        }
    )
    return out


def save_split_figure(summary: pd.DataFrame, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    piv = (
        summary.groupby(["split", "label"], as_index=False)["n_patients"]
        .sum()
        .pivot(index="label", columns="split", values="n_patients")
        .fillna(0)
    )
    for col in ("train", "val", "test"):
        if col not in piv.columns:
            piv[col] = 0
    piv = piv[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    piv.plot(kind="bar", ax=ax, color=["#3b6d9a", "#c4a35a", "#b33"])
    ax.set_ylabel("pacientes")
    ax.set_xlabel("")
    ax.set_title("Hold-out 70/15/15 — pacientes por PAM50")
    ax.legend(title="split")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_folds_figure(folds_tab: pd.DataFrame, out_path: Path, n_folds: int) -> Path:
    """Pacientes por PAM50 em cada fold, separando treino/val/teste."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lab = "label" if "label" in folds_tab.columns else "label_idx"
    labels = sorted(folds_tab[lab].astype(str).unique())
    roles = ["train", "val", "test"]
    colors = {"train": "#3b6d9a", "val": "#c4a35a", "test": "#b33"}
    fig, axes = plt.subplots(1, int(n_folds), figsize=(3.0 * int(n_folds), 3.6), sharey=True)
    if int(n_folds) == 1:
        axes = [axes]
    import numpy as np

    xs = np.arange(len(labels))
    for fi, ax in enumerate(axes):
        sub = folds_tab.loc[folds_tab["fold"] == fi]
        width = 0.26
        for ri, role in enumerate(roles):
            vals = [
                int(sub.loc[(sub["role"] == role) & (sub[lab].astype(str) == L), "n_patients"].sum())
                for L in labels
            ]
            ax.bar(xs + (ri - 1) * width, vals, width, label=role, color=colors[role])
        ax.set_xticks(xs)
        ax.set_xticklabels([L.split(".")[-1] for L in labels], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"fold {fi}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("pacientes")
    axes[-1].legend(fontsize=7, title="papel", title_fontsize=7)
    fig.suptitle(
        "Validação cruzada por paciente — cada paciente é teste em exatamente um fold", fontsize=10
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_split_report(summary: dict) -> None:
    proto = str(summary.get("protocol") or PROTOCOL_CV)
    oficial = "validacao cruzada (OOF)" if proto == PROTOCOL_CV else "hold-out 70/15/15"
    print("=" * 64)
    print("02 - SPLIT POR PACIENTE (PAM50 x sitio)")
    print("=" * 64)
    print(f"Protocolo  : {oficial}")
    print(f"Unidade    : patient_id  | seed={summary.get('seed')}  | {summary.get('stratify_by')}")
    print(f"Pacientes  : {summary.get('n_patients')}  | tiles QC={summary.get('n_tiles')}")
    print(f"Folds      : n={summary.get('n_folds')}  val={summary.get('val_frac_of_train')} do treino de cada fold")
    for row in summary.get("folds_sizes") or []:
        print(
            f"  fold {row.get('fold')}: train={row.get('train')}  val={row.get('val')}  test={row.get('test')}"
        )
    print(f"Cobertura  : {summary.get('oof_coverage', '—')}")
    print(f"Val estrat.: {summary.get('val_stratified', '—')}")
    print(f"Vazamento  : {summary.get('leak', 'ok — nenhum patient_id em dois splits')}")
    if proto == PROTOCOL_CV:
        print("Hold-out   : gerado apenas para comparacao com a pipeline A2E2 (nao e o oficial)")
    by = summary.get("n_patients_by_split") or {}
    print(
        f"  hold-out : train={by.get('train')}  val={by.get('val')}  test={by.get('test')}"
    )
    chk = summary.get("a2e2") or {}
    if chk.get("available"):
        print(
            f"A2E2 check : match={chk.get('match')}  same={chk.get('n_same')}  "
            f"diff={chk.get('n_diff')}  missing={chk.get('n_missing')}"
        )
    else:
        print("A2E2 check : manifesto antigo nao encontrado (ok)")
    print(f"Folds CSV  : {summary.get('folds_path')}")
    print(f"Hold-out   : {summary.get('holdout_path')}")
    print("=" * 64)


def _reuse_finished(cfg: Cfg, hold_p: Path, folds_p: Path) -> Optional[dict]:
    summ_p = hold_p.parent / "split_summary.json"
    if not (hold_p.is_file() and folds_p.is_file() and summ_p.is_file()):
        return None
    try:
        prev = json.loads(summ_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not prev.get("ok"):
        return None
    sp = cfg.get("splits") or {}
    # Todo parâmetro que muda o desenho do split entra aqui. Validar só seed e
    # train_frac deixava passar mudança de stratify_by / val_frac / n_folds,
    # e a etapa reaproveitava em silêncio um split com outro protocolo.
    wanted_num = {
        "train_frac": float(sp.get("train_frac") or 0.70),
        "val_frac": float(sp.get("val_frac") or 0.15),
        "val_frac_of_train": float(sp.get("val_frac_of_train") or 0.15),
    }
    for key, want in wanted_num.items():
        got = prev.get(key)
        if got is None or abs(float(got) - want) > 1e-9:
            print(f"[split] {key} mudou ({got} → {want}); recalculando.")
            return None
    if int(prev.get("seed") or -1) != int(cfg.get("seed") or 42):
        print("[split] seed mudou; recalculando.")
        return None
    if str(prev.get("stratify_by") or "") != str(sp.get("stratify_by") or "pam50_site"):
        print("[split] stratify_by mudou; recalculando.")
        return None
    if int(prev.get("n_folds") or -1) != int(sp.get("n_folds") or 5):
        print("[split] n_folds mudou; recalculando.")
        return None
    if str(prev.get("protocol") or "") != split_protocol(cfg):
        print("[split] protocolo mudou; recalculando.")
        return None
    print("[split] reusando split_holdout.csv / folds.csv")
    print_split_report(prev)
    return prev


def run_split(cfg: Cfg, *, force: bool = False) -> Cfg:
    """Grava folds.csv (protocolo oficial) e split_holdout.csv (comparação).

    Unidade = patient_id. Não splitar por tile. Cada paciente é teste em
    exatamente um fold, e a validação de cada fold é estratificada.
    Saída: results/manifests/folds.csv e results/manifests/split_holdout.csv.
    """
    man_dir = resolve(cfg, "results") / "manifests"
    hold_p = man_dir / "split_holdout.csv"
    folds_p = man_dir / "folds.csv"
    if not force:
        reused = _reuse_finished(cfg, hold_p, folds_p)
        if reused is not None:
            return reused

    qc_p = resolve(cfg, "qc_manifest")
    if not qc_p.is_file():
        raise FileNotFoundError(f"Manifesto QC ausente: {qc_p}. Rode o notebook 01.")

    etapa = progress(total=3, desc="02 — split por paciente")
    try:
        qc = pd.read_csv(qc_p)
        patients = _patients_from_qc(qc)
        sp = cfg.get("splits") or {}
        seed = int(cfg.get("seed") or 42)
        hold = assign_holdout_splits(
            patients,
            train_frac=float(sp.get("train_frac") or 0.70),
            val_frac=float(sp.get("val_frac") or 0.15),
            seed=seed,
            stratify_by=str(sp.get("stratify_by") or "pam50_site"),
        )
        hold = hold.merge(patients, on="patient_id", how="left")
        tiles = apply_holdout(qc, hold)
        etapa.update(1)

        n_folds = int(sp.get("n_folds") or 5)
        folds = make_folds_table(
            patients,
            n_splits=n_folds,
            seed=seed,
            val_frac_of_train=float(sp.get("val_frac_of_train") or 0.15),
            stratify_by=str(sp.get("stratify_by") or "pam50_site"),
        )
        # Sem estas duas asserções o OOF não é interpretável.
        assert_folds_cover_all_patients(folds, patients["patient_id"].astype(str))
        folds_tab = folds_class_table(folds, patients)
        etapa.update(1)

        man_dir.mkdir(parents=True, exist_ok=True)
        hold_out = hold[["patient_id", "split", "label", "label_idx", "site"]].sort_values("patient_id")
        hold_out.to_csv(hold_p, index=False, encoding="utf-8-sig")
        folds.to_csv(folds_p, index=False, encoding="utf-8-sig")
        folds_tab.to_csv(man_dir / "folds_by_label.csv", index=False, encoding="utf-8-sig")
        counts = _counts(tiles)
        counts.to_csv(man_dir / "split_by_site_label.csv", index=False, encoding="utf-8-sig")
        fig = save_split_figure(counts, man_dir / "split_pacientes_pam50.png")
        fig_folds = save_folds_figure(folds_tab, man_dir / "folds_pacientes_pam50.png", n_folds)
        chk = compare_to_a2e2(hold_out)
        by_p = hold_out["split"].value_counts().to_dict()
        by_t = tiles["split"].value_counts().to_dict()
        sizes = []
        for fi in range(n_folds):
            sub = folds.loc[folds["fold"] == fi]
            sizes.append(
                {
                    "fold": fi,
                    **{
                        role: int((sub["role"].astype(str) == role).sum())
                        for role in ("train", "val", "test")
                    },
                }
            )
        val_min_classes = min(
            int(folds_tab.loc[(folds_tab["fold"] == fi) & (folds_tab["role"] == "val"), "n_patients"].gt(0).sum())
            for fi in range(n_folds)
        )
        summary = {
            "ok": True,
            "status": "ok",
            "stage": "02",
            "protocol": split_protocol(cfg),
            "seed": seed,
            "stratify_by": str(sp.get("stratify_by") or "pam50_site"),
            "train_frac": float(sp.get("train_frac") or 0.70),
            "val_frac": float(sp.get("val_frac") or 0.15),
            "val_frac_of_train": float(sp.get("val_frac_of_train") or 0.15),
            "n_folds": n_folds,
            "n_patients": int(patients["patient_id"].nunique()),
            "n_tiles": int(len(tiles)),
            "folds_sizes": sizes,
            "oof_coverage": f"ok — cada um dos {int(patients['patient_id'].nunique())} pacientes é teste em exatamente 1 fold",
            "val_stratified": f"ok — a val de cada fold cobre {val_min_classes} das 5 classes PAM50 (mínimo entre folds)",
            "n_patients_by_split": {k: int(v) for k, v in sorted(by_p.items())},
            "n_tiles_by_split": {k: int(v) for k, v in sorted(by_t.items())},
            "leak": "ok — nenhum patient_id em dois splits",
            "a2e2": chk,
            "holdout_path": str(hold_p),
            "folds_path": str(folds_p),
            "folds_table_path": str(man_dir / "folds_by_label.csv"),
            "counts_path": str(man_dir / "split_by_site_label.csv"),
            "fig_path": str(fig),
            "folds_fig_path": str(fig_folds),
        }
        (man_dir / "split_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        etapa.update(1)
        print_split_report(summary)
        return summary
    finally:
        etapa.close()
