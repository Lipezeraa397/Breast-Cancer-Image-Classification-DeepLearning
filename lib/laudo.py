"""Etapa 10 — laudo PDF + HTML a partir dos sidecars já gravados em results/.

Regra de leitura: esta etapa **não recalcula nada**. Ela consolida o que as
etapas 00–09 gravaram em disco. Etapa sem artefacto aparece como
"não executada" — é isso que torna o laudo uma prova do que de fato correu,
e não uma promessa do que o YAML pretendia.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Optional

from lib.common import project_root

Cfg = dict[str, Any]

PAGE_MARGIN = 36  # pt


# -----------------------------------------------------------------------------
# Leitura tolerante
# -----------------------------------------------------------------------------


def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _read_csv(path: Path):
    if not path.is_file():
        return None
    try:
        import pandas as pd

        return pd.read_csv(path)
    except Exception:
        return None


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, float):
        if v.is_integer():
            return f"{int(v):,}"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


# -----------------------------------------------------------------------------
# Coleta por etapa
# -----------------------------------------------------------------------------


def collect_stages(results: Path, cfg: Optional[Cfg] = None) -> list[dict[str, Any]]:
    """Uma entrada por etapa, com status, pares chave/valor e figuras."""
    cfg = cfg or {}
    man = results / "manifests"
    rel = results / "relatorios"
    venn = rel / "venn"
    out: list[dict[str, Any]] = []

    hw = _read_json(results / "hardware_profile.json")
    rows = []
    if hw:
        det = hw.get("machine_detected") or {}
        bat = (hw.get("batches") or {}).get("cnn_effective") or {}
        rows = [
            ("Perfil de hardware", hw.get("profile_name")),
            ("CPU detectada", det.get("cpu_model")),
            ("GPU detectada", det.get("gpu_name")),
            ("VRAM (GB)", det.get("vram_gb")),
            ("Workers do DataLoader", (hw.get("dataloader") or {}).get("num_workers")),
            ("Batch efetivo por CNN", ", ".join(f"{k}={v}" for k, v in bat.items()) or None),
        ]
    out.append({"id": "00", "title": "Configuração e hardware", "ok": bool(hw), "rows": rows, "figs": []})

    qc = _read_json(man / "qc" / "qc_summary.json")
    rows, figs = [], []
    if qc:
        by_site = qc.get("by_site") or {}
        rows = [
            ("Tiles indexados", qc.get("n_in")),
            ("Tiles com PAM50", qc.get("n_labeled")),
            ("Mantidos pelo QC", f"{_fmt(qc.get('n_keep'))} ({qc.get('keep_pct')}%)"),
            ("Descartados", qc.get("n_drop")),
            ("Tiles ilegíveis", qc.get("n_failed_read")),
            ("Pacientes / lâminas", f"{_fmt(qc.get('n_patients'))} / {_fmt(qc.get('n_slides'))}"),
            ("Critério", f"tecido >= {(qc.get('qc_config') or {}).get('min_tissue_ratio')} (luma >= {(qc.get('qc_config') or {}).get('white_brightness_threshold')})"),
        ]
        for site, v in by_site.items():
            rows.append((f"Sítio {site}", f"{_fmt(v.get('n_keep'))} / {_fmt(v.get('n_in'))} ({v.get('keep_pct')}%)"))
        figs = [p for p in (qc.get("hist_path"), qc.get("samples_path")) if p]
    out.append({"id": "01", "title": "QC de tecido", "ok": bool(qc), "rows": rows, "figs": figs})

    sp = _read_json(man / "split_summary.json")
    rows, figs, table = [], [], None
    if sp:
        cv = str(sp.get("protocol") or "cross_validation") != "holdout"
        by_p = sp.get("n_patients_by_split") or {}
        rows = [
            (
                "Protocolo oficial",
                "validação cruzada de 5 folds (out-of-fold)" if cv else "hold-out 70/15/15",
            ),
            ("Unidade do split", "patient_id"),
            ("Estratificação", sp.get("stratify_by")),
            ("Seed", sp.get("seed")),
            ("Total de pacientes", sp.get("n_patients")),
            ("Tiles no universo QC", sp.get("n_tiles")),
            ("Folds", sp.get("n_folds")),
            ("Cobertura out-of-fold", sp.get("oof_coverage")),
            ("Validação estratificada", sp.get("val_stratified")),
            ("Verificação de vazamento", sp.get("leak")),
        ]
        if cv:
            rows.append(
                ("Hold-out", f"gerado só para comparação com a A2E2 "
                 f"({by_p.get('train')}/{by_p.get('val')}/{by_p.get('test')})")
            )
        else:
            rows.append(
                ("Pacientes train / val / test", f"{by_p.get('train')} / {by_p.get('val')} / {by_p.get('test')}")
            )
        sizes = sp.get("folds_sizes") or []
        if sizes:
            table = [["fold", "treino", "validação", "teste"]] + [
                [str(r.get("fold")), str(r.get("train")), str(r.get("val")), str(r.get("test"))]
                for r in sizes
            ]
        figs = [p for p in (sp.get("folds_fig_path"), sp.get("fig_path")) if p]
    out.append(
        {
            "id": "02",
            "title": "Split por paciente",
            "ok": bool(sp),
            "rows": rows,
            "figs": figs,
            "table": table,
        }
    )

    tu = _read_json(man / "tumor" / "tumor_summary.json")
    rows, figs = [], []
    if tu:
        rows = [
            ("Limiar (Youden no val BCSS)", tu.get("threshold")),
            ("Checkpoint", Path(str(tu.get("ckpt") or "")).name or None),
            ("Exclusão no treino do filtro", ", ".join(tu.get("exclude_prefixes") or []) or "—"),
            ("AUC val do filtro", tu.get("filter_val_auc")),
            ("Tiles de entrada (QC)", tu.get("n_in")),
            ("Tiles com p >= limiar", tu.get("n_keep_raw")),
            ("Universo tumor_f5", tu.get("n_out")),
            ("Pacientes restaurados (saco vazio)", tu.get("n_restored_patients")),
        ]
        figs = [
            p
            for p in (tu.get("hist_path"), tu.get("samples_path"), tu.get("filter_curves_path"))
            if p
        ]
    out.append({"id": "03", "title": "Filtro tumoral", "ok": bool(tu), "rows": rows, "figs": figs})

    for sid, title, fname, key in (
        ("04", "Treino das 4 CNNs", "cnn_train_summary.json", "cnn"),
        ("05", "Phikon — probe congelado", "phikon_train_summary.json", "phikon"),
        ("051", "UNI v1 — probe congelado", "uni_train_summary.json", "uni"),
    ):
        blob = _read_json(rel / fname)
        rows, figs = [], []
        if blob:
            cv = str(blob.get("protocol") or "cross_validation") != "holdout"
            rows.append(
                ("Protocolo", "um treino por fold, predições consolidadas em OOF" if cv else "hold-out")
            )
            metric = (cfg.get(key) or {}).get("checkpoint_metric")
            if metric:
                rows.append(("Métrica do checkpoint", metric))
            hw_stage = blob.get("hw_stage") or {}
            if hw_stage.get("ok"):
                st = hw_stage.get("stats") or {}
                def _hw(key):
                    blob_st = st.get(key) or {}
                    return blob_st.get("mean")
                rows.append(("Amostras de máquina", hw_stage.get("n_rows")))
                rows.append(("Duração amostrada (min)", hw_stage.get("duration_min")))
                rows.append(("GPU util média (%)", _hw("gpu_util_pct")))
                rows.append(("VRAM média (MiB)", _hw("gpu_mem_used_mb")))
                rows.append(("Potência GPU média (W)", _hw("gpu_power_w")))
                rows.append(("Temp. GPU média (°C)", _hw("gpu_temp_c")))
                rows.append(("CPU util média (%)", _hw("cpu_percent")))
                rows.append(("Clock CPU médio (MHz)", _hw("cpu_freq_mhz")))
                rows.append(("Temp. CPU média (°C)", _hw("cpu_temp_c") if _hw("cpu_temp_c") is not None else "N/A"))
                rows.append(("RAM sistema média (%)", _hw("ram_percent")))
                rows.append(("Energia GPU estimada (Wh)", hw_stage.get("gpu_energy_wh")))
                rows.append(("TDP CPU de placa (W)", hw_stage.get("cpu_tdp_w")))
            models = blob.get("models") or blob.get("results") or {}
            if key in ("phikon", "uni") and blob.get("folds"):
                models = {key: blob}
            if isinstance(models, dict):
                for mk, res in models.items():
                    if not isinstance(res, dict):
                        continue
                    per = res.get("folds")
                    if isinstance(per, dict) and per:
                        eps = [str(_fmt(r.get("best_epoch"))) for _, r in sorted(per.items(), key=lambda kv: int(kv[0]))]
                        rows.append(
                            (
                                mk,
                                f"{len(per)} folds · val média {_fmt(res.get('mean_best_val_f1'))} "
                                f"· OOF tile F1 {_fmt(res.get('oof_f1_tile'))} · épocas [{', '.join(eps)}]",
                            )
                        )
                    else:
                        rows.append(
                            (
                                mk,
                                f"best ep {_fmt(res.get('best_epoch'))} · val {_fmt(res.get('best_val_f1'))} "
                                f"· teste tile F1 {_fmt(res.get('test_f1_tile'))}",
                            )
                        )
            if len(rows) <= 2:
                rows += [(k, v) for k, v in blob.items() if not isinstance(v, (dict, list))][:8]
            base = results / "checkpoints"
            stage_hw = hw_stage.get("fig")
            if stage_hw and Path(stage_hw).is_file():
                figs.append(str(stage_hw))
            for mk in models:
                cands = [
                    *sorted((base / str(mk)).glob("figuras/01_*.png")),
                    *sorted((base / str(mk)).glob("fold*/figuras/01_*.png")),
                    *sorted((base / str(mk)).glob("fold*/figuras/02_*.png")),
                    *sorted((base / str(mk)).glob("figuras/06_*.png")),
                    *sorted((base / str(mk)).glob("fold*/figuras/06_*.png")),
                    base / str(mk) / "curvas.png",
                    *sorted((base / str(mk)).glob("fold*/curvas.png")),
                ]
                for cand in cands:
                    if cand.is_file() and len(figs) < 8:
                        figs.append(str(cand))
        out.append({"id": sid, "title": title, "ok": bool(blob), "rows": rows, "figs": figs})

    tab = _read_csv(rel / "TABELA_OFICIAL_PACIENTE.csv")
    rows, figs, table = [], [], None
    if tab is not None and len(tab):
        cols = [
            c
            for c in ("model", "n", "acc", "f1_macro", "f1_ci_lo", "f1_ci_hi", "f1_fold_sd")
            if c in tab.columns
        ]
        head = ["modelo", "N", "acurácia", "F1-macro", "IC 2,5%", "IC 97,5%", "DP folds"][: len(cols)]
        body = [
            [
                str(r[c]) if c == "model" else (f"{float(r[c]):.3f}" if isinstance(r[c], float) else str(r[c]))
                for c in cols
            ]
            for _, r in tab.iterrows()
        ]
        table = [head] + body
        proto = str(tab["protocol"].iloc[0]) if "protocol" in tab.columns else "?"
        rows = [
            ("Agregação", "voto mole (média das softmax por paciente)"),
            ("Protocolo", "out-of-fold de 5 folds" if proto.startswith("oof") else proto),
            ("Modelos na tabela", len(tab)),
            ("Incerteza", "IC 95% por bootstrap de paciente + desvio-padrão entre folds"),
        ]
        if "n_restored" in tab.columns and tab["n_restored"].notna().any():
            rows.append(
                (
                    "Pacientes restaurados (item 6)",
                    f"{_fmt(tab['n_restored'].dropna().max())} — desempenho separado em TABELA_RESTORED_QC.csv",
                )
            )
        disp = rel / "dispersao_f1_paciente.png"
        figs = ([str(disp)] if disp.is_file() else []) + [
            str(p) for p in sorted(rel.glob("cm_paciente_*.png"))
        ][:2]
    out.append(
        {
            "id": "06",
            "title": "Voto no paciente — tabela oficial",
            "ok": table is not None,
            "rows": rows,
            "figs": figs,
            "table": table,
        }
    )

    ex = _read_json(venn / "explain_summary.json")
    rows, figs = [], []
    if ex:
        rows = [
            ("Tiles no consenso", ex.get("n_tiles")),
            ("Overlays gerados", len(ex.get("overlays") or [])),
            (
                "Grad-CAM principal",
                f"{len(ex.get('gradcam_family') or [])} painéis por região de família "
                f"({', '.join(ex.get('cam_family_regions') or [])})",
            ),
            (
                "Grad-CAM complemento",
                f"{len(ex.get('gradcam_certainty') or [])} painéis por grupo de certeza "
                f"({', '.join(ex.get('cam_certainty_groups') or [])})",
            ),
        ]
        for r in ex.get("family_preview") or []:
            rows.append((f"Região {r.get('region')}", f"{_fmt(r.get('n'))} ({r.get('pct')}%)"))
        figs = [
            p
            for p in (
                ex.get("venn4_path"),
                ex.get("upset_path"),
                ex.get("venn2_family_path"),
                ex.get("agreement_path"),
            )
            if p
        ]
    out.append({"id": "07", "title": "Consenso, Venn e Grad-CAM", "ok": bool(ex), "rows": rows, "figs": figs})

    bg = _read_csv(rel / "background_tests.csv")
    mc = _read_csv(rel / "FUNDOS_MCNEMAR_PACIENTE.csv")
    rows, table = [], None
    bgj = _read_json(rel / "background_summary.json")
    if bg is not None and len(bg):
        rows = [("Fundos testados", ", ".join(sorted(bg["bg"].astype(str).unique())))]
        cv = str((bgj or {}).get("protocol") or "cross_validation") != "holdout"
        rows.append(
            (
                "Aplicação",
                "on-the-fly no teste de cada fold; predições dos folds concatenadas"
                if cv
                else "somente no split de teste, on-the-fly",
            )
        )
    if mc is not None and len(mc):
        cols = [c for c in ("model", "pair", "n_discordant", "p_exact", "p_holm") if c in mc.columns]
        head = ["modelo", "par", "discord.", "p exato", "p Holm"][: len(cols)]
        body = [
            [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols] for _, r in mc.iterrows()
        ]
        table = [head] + body
        rows.append(("Teste", "McNemar binomial exato, ajuste de Holm"))
    out.append(
        {
            "id": "08",
            "title": "Robustez a fundos (McNemar)",
            "ok": bg is not None and len(bg) > 0,
            "rows": rows,
            "figs": [],
            "table": table,
        }
    )

    mil = _read_json(results / "mil" / "mil_summary.json") or _read_json(rel / "mil_summary.json")
    milcsv = _read_csv(rel / "MIL_PACIENTE.csv")
    rows, figs, table = [], [], None
    if mil:
        rows = [(k, v) for k, v in mil.items() if not isinstance(v, (dict, list))][:8]
    if milcsv is not None and len(milcsv):
        rows.append(("Linhas na tabela MIL", len(milcsv)))
    ab = _read_csv(rel / "MIL_UNIVERSO_A_vs_B.csv")
    if ab is not None and len(ab):
        cols = [c for c in ("universo", "descricao", "n_tiles", "n_patients", "f1_macro", "f1_ci_lo", "f1_ci_hi") if c in ab.columns]
        head = ["universo", "descrição", "tiles", "pacientes", "F1-macro", "IC 2,5%", "IC 97,5%"][: len(cols)]
        table = [head] + [
            [f"{float(r[c]):.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
            for _, r in ab.iterrows()
        ]
        rows.append(("Experimento A vs B (item 6)", "A = pós-filtro tumoral, B = universo QC sem filtro"))
    abl = _read_csv(rel / "MIL_ABLACAO_DESBALANCEAMENTO.csv")
    if abl is not None and len(abl):
        best = abl.loc[abl["f1_macro"].astype(float).idxmax()]
        rows.append(
            (
                "Ablação de desbalanceamento (item 16)",
                f"{len(abl)} variantes; melhor = {best.get('variant')} (F1 {float(best['f1_macro']):.3f})",
            )
        )
    cand = results / "checkpoints" / "mil" / "cm_paciente_mil.png"
    if cand.is_file():
        figs.append(str(cand))
    out.append(
        {
            "id": "09",
            "title": "Apêndice — MIL com atenção",
            "ok": bool(mil) or (milcsv is not None and len(milcsv) > 0),
            "rows": rows,
            "figs": figs,
            "table": table,
        }
    )
    return out


# -----------------------------------------------------------------------------
# Montagem do PDF
# -----------------------------------------------------------------------------


def build_pdf(cfg: Cfg, stages: list[dict[str, Any]], dest: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image as RLImage,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1x", parent=ss["Heading1"], fontSize=15, spaceAfter=8)
    h2 = ParagraphStyle("h2x", parent=ss["Heading2"], fontSize=11.5, spaceBefore=10, spaceAfter=5)
    body = ParagraphStyle("bodyx", parent=ss["BodyText"], fontSize=9, leading=12.5)
    small = ParagraphStyle("smallx", parent=ss["BodyText"], fontSize=7.5, leading=9.5, textColor=colors.grey)
    center = ParagraphStyle("centerx", parent=body, alignment=TA_CENTER)

    doc = SimpleDocTemplate(
        str(dest),
        pagesize=A4,
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN,
        bottomMargin=PAGE_MARGIN,
        title="Laudo do pipeline PAM50",
        author="Filipe da Costa Budin — UTFPR",
    )
    avail = A4[0] - 2 * PAGE_MARGIN

    story: list[Any] = []
    story.append(Paragraph("Laudo do pipeline PAM50", h1))
    story.append(
        Paragraph(
            "Classificação de subtipos moleculares PAM50 (5 classes) em tiles de histopatologia "
            "H&amp;E do TCGA-BRCA (sítios A2 e E2). Quatro CNNs ImageNet mais o Phikon como "
            "comparador congelado. Métrica-rainha: F1-macro no paciente, com split por paciente.",
            body,
        )
    )
    story.append(Spacer(1, 6))
    meta = [
        ["Projeto", str(cfg.get("project_name") or "pam50_notebooks")],
        ["Classes", ", ".join(cfg.get("class_names") or [])],
        ["Seed", str(cfg.get("seed") or 42)],
        ["Métrica-rainha", str(cfg.get("metric_queen") or "f1_macro_patient")],
        ["Perfil de hardware", str(cfg.get("_profile_name") or "—")],
        ["Gerado em", datetime.now().strftime("%d/%m/%Y %H:%M")],
    ]
    t = Table(meta, colWidths=[avail * 0.28, avail * 0.72])
    t.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f2f2")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 10))

    done = [s for s in stages if s["ok"]]
    story.append(
        Paragraph(
            f"<b>Etapas com artefacto em disco: {len(done)} de {len(stages)}.</b> "
            "Etapa sem artefacto aparece abaixo como <i>não executada</i>: este laudo relata "
            "o que correu, não o que estava configurado.",
            body,
        )
    )
    story.append(Spacer(1, 4))
    idx = [["Etapa", "Nome", "Situação"]] + [
        [s["id"], s["title"], "executada" if s["ok"] else "NÃO executada"] for s in stages
    ]
    t = Table(idx, colWidths=[avail * 0.10, avail * 0.60, avail * 0.30])
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i, s in enumerate(stages, start=1):
        if not s["ok"]:
            style.append(("TEXTCOLOR", (2, i), (2, i), colors.HexColor("#b32020")))
    t.setStyle(TableStyle(style))
    story.append(t)

    for s in stages:
        story.append(PageBreak())
        story.append(Paragraph(f"Etapa {s['id']} — {s['title']}", h2))
        if not s["ok"]:
            story.append(
                Paragraph(
                    "<b>Não executada.</b> Nenhum artefacto desta etapa foi encontrado em "
                    "<font face='Courier'>results/</font>. Rode o notebook correspondente.",
                    body,
                )
            )
            continue
        rows = [[str(k), _fmt(v)] for k, v in (s.get("rows") or []) if v is not None]
        if rows:
            t = Table(rows, colWidths=[avail * 0.42, avail * 0.58])
            t.setStyle(
                TableStyle(
                    [
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f7f7f7")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 8))
        tbl = s.get("table")
        if tbl:
            n_col = len(tbl[0])
            t = Table(tbl, colWidths=[avail / n_col] * n_col, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 8))
        for fig in s.get("figs") or []:
            p = Path(str(fig))
            if not p.is_file():
                continue
            try:
                from PIL import Image as PILImage

                with PILImage.open(p) as im:
                    w, h = im.size
                scale = min(avail / float(w), (170 * mm) / float(h))
                story.append(RLImage(str(p), width=w * scale, height=h * scale))
                story.append(Paragraph(p.name, small))
                story.append(Spacer(1, 6))
            except Exception:
                continue

    story.append(PageBreak())
    story.append(Paragraph("Notas de leitura", h2))
    story.append(
        Paragraph(
            "1. O F1-macro é sempre calculado sobre as 5 classes PAM50 com "
            "<font face='Courier'>zero_division=0</font>: classe ausente no teste conta zero, "
            "em vez de sair da média. É a escolha conservadora.<br/>"
            "2. Os intervalos de confiança vêm de bootstrap reamostrando <b>pacientes</b>, "
            "não tiles. Com poucas dezenas de pacientes eles são largos por construção — "
            "compare modelos pelo intervalo, não pelo ponto.<br/>"
            "3. O baseline <font face='Courier'>sempre_LumA</font> é o piso de referência: "
            "LumA é a classe majoritária da coorte.<br/>"
            "4. Fundos gaussiano, blur e preto entram apenas no teste. Treinar com fundo sintético "
            "cria atalho de ruído e invalida a comparação.",
            body,
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Laudo gerado por lib/laudo.py — etapa 10 do pipeline.", center))
    doc.build(story)
    return dest


# -----------------------------------------------------------------------------
# Montagem do HTML interativo (ficheiro único, sem internet)
# -----------------------------------------------------------------------------

_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_IMG_MAX_BYTES = 8 * 1024 * 1024

_LAUDO_CSS = """
:root {
  --bg: #0f1115; --bg-elev: #171a21; --stroke: #2a3040; --stroke-2: #1e2430;
  --text: #e8eaef; --muted: #9aa3b2; --dim: #6d7686; --accent: #6ea8ff;
  --ok: #3ecf8e; --warn: #e6b450; --danger: #f07178; --info: #6ea8ff;
  --radius: 8px; --font: "Segoe UI", system-ui, -apple-system, sans-serif;
  --mono: "Cascadia Code", "Consolas", ui-monospace, monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font: 15px/1.5 var(--font); }
a { color: var(--accent); }
.wrap { max-width: 1080px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; font-weight: 640; line-height: 1.25; margin: 0 0 8px; }
h2 { font-size: 18px; font-weight: 620; margin: 28px 0 10px; }
h3 { font-size: 15px; font-weight: 620; margin: 16px 0 8px; }
p { margin: 0 0 10px; }
.lede { color: var(--muted); max-width: 72ch; }
.foot { color: var(--dim); font-size: 12px; margin-top: 36px; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 22px 0 24px; }
.tab {
  background: transparent; color: var(--muted); border: 1px solid var(--stroke);
  border-radius: 999px; padding: 6px 12px; cursor: pointer; font: inherit;
}
.tab[aria-selected="true"] { background: #243044; color: var(--text); border-color: #3a4a66; }
.tab.miss { color: var(--danger); border-color: #5a3038; }
.tab:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.panel { display: none; }
.panel.active { display: block; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.stat {
  background: var(--bg-elev); border: 1px solid var(--stroke-2); border-radius: var(--radius);
  padding: 14px 16px;
}
.stat b { display: block; font-size: 26px; font-weight: 650; line-height: 1.1; }
.stat span { display: block; color: var(--muted); font-size: 12px; margin-top: 4px; }
.ok { color: var(--ok); } .info { color: var(--info); } .warn { color: var(--warn); } .danger { color: var(--danger); }
.callout {
  border: 1px solid var(--stroke); border-left: 3px solid var(--accent);
  background: var(--bg-elev); border-radius: var(--radius); padding: 12px 14px; margin: 16px 0;
}
.callout.warn { border-left-color: var(--warn); }
.callout.danger { border-left-color: var(--danger); }
.callout .t { font-weight: 620; margin-bottom: 4px; }
.callout p { color: var(--muted); margin: 0; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
.caption { color: var(--dim); font-size: 12px; margin-top: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--stroke-2); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 12px; }
tbody tr:nth-child(even) { background: #14181f; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 8px; }
.dot.ok { background: var(--ok); } .dot.danger { background: var(--danger); }
code { font-family: var(--mono); font-size: 0.9em; background: #1c222c; padding: 1px 5px; border-radius: 4px; }
.kv { margin: 12px 0 18px; }
.idx-row { cursor: pointer; }
.idx-row:hover td { background: #1c2430; }
.filter { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 13px; margin: 8px 0; }
.filter select {
  background: var(--bg-elev); color: var(--text); border: 1px solid var(--stroke);
  border-radius: 6px; padding: 4px 8px; font: inherit;
}
.gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin: 16px 0; }
.fig { margin: 0; background: var(--bg-elev); border: 1px solid var(--stroke-2); border-radius: var(--radius); overflow: hidden; }
.fig img { display: block; width: 100%; height: auto; cursor: zoom-in; background: #0b0d12; }
.fig figcaption { color: var(--dim); font-size: 12px; padding: 8px 10px; }
.chart { position: relative; }
.legend { display: flex; flex-wrap: wrap; gap: 12px 18px; font-size: 12px; color: var(--muted); margin-top: 8px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.tip {
  position: absolute; pointer-events: none; background: #0b0d12; color: var(--text);
  border: 1px solid var(--stroke); border-radius: 6px; padding: 6px 8px; font-size: 12px;
  display: none; z-index: 5; white-space: nowrap;
}
.lb {
  position: fixed; inset: 0; background: rgba(8,10,14,.92); display: none;
  align-items: center; justify-content: center; z-index: 20; padding: 24px; flex-direction: column;
}
.lb.open { display: flex; }
.lb img { max-width: min(96vw, 1400px); max-height: 86vh; object-fit: contain; }
.lb p { color: var(--muted); margin-top: 10px; }
.lb-x {
  position: absolute; top: 16px; right: 20px; background: transparent; color: var(--text);
  border: 1px solid var(--stroke); border-radius: 999px; width: 36px; height: 36px;
  cursor: pointer; font-size: 20px;
}
.notes { color: var(--muted); }
.notes li { margin: 0 0 10px; }
@media (max-width: 800px) { .stats, .grid2 { grid-template-columns: 1fr 1fr; } }
@media (max-width: 560px) { .stats, .grid2 { grid-template-columns: 1fr; } }
@media print {
  .tabs, .lb, .lb-x, .filter { display: none !important; }
  .panel { display: block !important; page-break-inside: avoid; }
  .fig img { cursor: default; }
}
"""

_LAUDO_NOTES = [
    "O F1-macro é sempre calculado sobre as 5 classes PAM50 com zero_division=0: classe ausente no teste conta zero, em vez de sair da média. É a escolha conservadora.",
    "Os intervalos de confiança vêm de bootstrap reamostrando pacientes, não tiles. Com poucas dezenas de pacientes eles são largos por construção — compare modelos pelo intervalo, não pelo ponto.",
    "O baseline sempre_LumA é o piso de referência: LumA é a classe majoritária da coorte.",
    "Fundos gaussiano, blur e preto entram apenas no teste. Treinar com fundo sintético cria atalho de ruído e invalida a comparação.",
]


def _as_file(fig: Any) -> Optional[Path]:
    p = Path(str(fig))
    if p.is_file():
        return p
    alt = project_root() / p
    return alt if alt.is_file() else None


def _data_uri(path: Path) -> Optional[str]:
    if path.stat().st_size > _IMG_MAX_BYTES:
        return None
    mime = _MIME.get(path.suffix.lower(), "application/octet-stream")
    payload = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _e(v: Any) -> str:
    return escape("" if v is None else str(v))


def _html_kv(rows: list) -> str:
    body = "".join(
        f"<tr><th>{_e(k)}</th><td>{_e(_fmt(v))}</td></tr>"
        for k, v in rows
        if v is not None
    )
    if not body:
        return ""
    return f'<table class="kv"><tbody>{body}</tbody></table>'


def _html_table(tbl: list, table_id: str) -> str:
    if not tbl:
        return ""
    head, *body = tbl
    opts = ""
    filt = ""
    if head and str(head[0]).lower() in {"modelo", "model", "universo"}:
        seen = []
        for row in body:
            if not row:
                continue
            val = str(row[0])
            if val not in seen:
                seen.append(val)
                opts += f'<option value="{_e(val)}">{_e(val)}</option>'
        if opts:
            filt = (
                f'<label class="filter">Filtrar primeira coluna '
                f'<select data-filter="{_e(table_id)}"><option value="">todos</option>{opts}</select>'
                f"</label>"
            )
    th = "".join(f"<th>{_e(c)}</th>" for c in head)
    trs = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in body)
    return f'{filt}<table id="{_e(table_id)}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


def _html_gallery(figs: list) -> str:
    cards = []
    skipped = []
    for fig in figs:
        p = _as_file(fig)
        if p is None:
            continue
        uri = _data_uri(p)
        if uri is None:
            skipped.append(p.name)
            continue
        cards.append(
            f'<figure class="fig"><img src="{uri}" alt="{_e(p.name)}" '
            f'data-cap="{_e(p.name)}"><figcaption>{_e(p.name)}</figcaption></figure>'
        )
    extra = ""
    if skipped:
        extra = (
            f'<p class="caption">Figuras acima de 8 MB não foram embutidas: '
            f'{_e(", ".join(skipped))}</p>'
        )
    if not cards:
        return extra
    return f'<div class="gallery">{"".join(cards)}</div>{extra}'


def _f1_chart_data(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for s in stages:
        if s.get("id") != "06" or not s.get("table"):
            continue
        head, *body = s["table"]
        keys = [str(h) for h in head]

        def col(*names: str) -> Optional[int]:
            low = [k.lower() for k in keys]
            for n in names:
                if n.lower() in low:
                    return low.index(n.lower())
            return None

        i_m, i_f = col("modelo", "model"), col("F1-macro", "f1_macro")
        i_lo, i_hi = col("IC 2,5%", "f1_ci_lo"), col("IC 97,5%", "f1_ci_hi")
        if i_m is None or i_f is None:
            return []
        out = []
        for row in body:
            try:
                item = {"name": str(row[i_m]), "f1": float(row[i_f])}
            except (TypeError, ValueError, IndexError):
                continue
            if i_lo is not None:
                try:
                    item["lo"] = float(row[i_lo])
                except (TypeError, ValueError, IndexError):
                    pass
            if i_hi is not None:
                try:
                    item["hi"] = float(row[i_hi])
                except (TypeError, ValueError, IndexError):
                    pass
            out.append(item)
        return out
    return []


def _fold_chart_data(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for s in stages:
        if s.get("id") != "02" or not s.get("table"):
            continue
        head, *body = s["table"]
        keys = [str(h).lower() for h in head]
        try:
            i_f, i_tr, i_va, i_te = keys.index("fold"), keys.index("treino"), keys.index("validação"), keys.index("teste")
        except ValueError:
            return []
        out = []
        for row in body:
            try:
                out.append(
                    {
                        "fold": str(row[i_f]),
                        "train": int(float(row[i_tr])),
                        "val": int(float(row[i_va])),
                        "test": int(float(row[i_te])),
                    }
                )
            except (TypeError, ValueError, IndexError):
                continue
        return out
    return []


def _stage_panel(s: dict[str, Any]) -> str:
    sid = _e(s["id"])
    title = _e(s["title"])
    if not s.get("ok"):
        body = (
            '<div class="callout danger"><div class="t">Não executada</div>'
            "<p>Nenhum artefacto desta etapa foi encontrado em <code>results/</code>. "
            "Rode o notebook correspondente.</p></div>"
        )
    else:
        body = _html_kv(list(s.get("rows") or []))
        body += _html_table(list(s.get("table") or []), f"tbl-{sid}")
        body += _html_gallery(list(s.get("figs") or []))
        if not body.strip():
            body = "<p class=\"lede\">Etapa executada, sem pares chave/valor nem figuras para mostrar.</p>"
    return (
        f'<section class="panel" id="p-{sid}" role="tabpanel" aria-labelledby="t-{sid}" hidden>'
        f"<h2>Etapa {sid} — {title}</h2>{body}</section>"
    )


def build_html(cfg: Cfg, stages: list[dict[str, Any]], dest: Path) -> Path:
    """HTML autônomo: abas, tabelas filtráveis, figuras em base64, gráficos SVG."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = [s for s in stages if s["ok"]]
    missing = [s for s in stages if not s["ok"]]
    when = datetime.now().strftime("%d/%m/%Y %H:%M")
    n_ok, n_all = len(done), len(stages)
    miss_cls = "ok" if n_ok == n_all else ("warn" if n_ok else "danger")
    f1_data = _f1_chart_data(stages)
    fold_data = _fold_chart_data(stages)

    tabs = ['<button class="tab" role="tab" id="t-visao" aria-selected="true" aria-controls="p-visao">Visão geral</button>']
    for s in stages:
        miss = "" if s["ok"] else " miss"
        tabs.append(
            f'<button class="tab{miss}" role="tab" id="t-{_e(s["id"])}" aria-selected="false" '
            f'aria-controls="p-{_e(s["id"])}">{_e(s["id"])}</button>'
        )
    tabs.append(
        '<button class="tab" role="tab" id="t-notas" aria-selected="false" aria-controls="p-notas">Notas</button>'
    )

    idx_rows = "".join(
        f'<tr class="idx-row" data-target="p-{_e(s["id"])}">'
        f'<td><span class="dot {"ok" if s["ok"] else "danger"}"></span>{_e(s["id"])}</td>'
        f'<td>{_e(s["title"])}</td>'
        f'<td class="{"ok" if s["ok"] else "danger"}">{"executada" if s["ok"] else "não executada"}</td>'
        f"</tr>"
        for s in stages
    )

    charts = []
    if f1_data:
        charts.append(
            "<div><h3>F1-macro no paciente</h3>"
            '<div class="chart" id="f1-wrap"></div>'
            '<p class="caption">Tabela oficial (etapa 06). Barras = ponto; traços = IC 95% por bootstrap de paciente. '
            "Passe o cursor nas barras.</p></div>"
        )
    if fold_data:
        charts.append(
            "<div><h3>Tamanho dos folds</h3>"
            '<div class="chart" id="folds-wrap"></div>'
            '<p class="caption">Pacientes por papel em cada fold (etapa 02). Clique numa etapa da barra de abas para o detalhe.</p></div>'
        )
    chart_block = f'<div class="grid2">{"".join(charts)}</div>' if charts else ""

    pend = ""
    if missing:
        names = ", ".join(f'{s["id"]} ({s["title"]})' for s in missing)
        pend = (
            f'<div class="callout warn"><div class="t">Etapas sem artefacto</div>'
            f"<p>{_e(names)}. Este laudo relata o que correu, não o que o YAML pretendia.</p></div>"
        )

    visao = f"""
    <section class="panel active" id="p-visao" role="tabpanel" aria-labelledby="t-visao">
      <div class="stats">
        <div class="stat"><b class="{miss_cls}">{n_ok}/{n_all}</b><span>Etapas com artefacto</span></div>
        <div class="stat"><b>{_e(cfg.get("_profile_name") or "—")}</b><span>Perfil de hardware</span></div>
        <div class="stat"><b class="info">{_e(cfg.get("metric_queen") or "f1_macro_patient")}</b><span>Métrica-rainha</span></div>
        <div class="stat"><b>{_e(when)}</b><span>Gerado em</span></div>
      </div>
      <div class="callout">
        <div class="t">Contrato do laudo</div>
        <p>Nada é recalculado aqui. O PDF e este HTML leem os sidecars das etapas 00–09.
        Clique numa linha da tabela para abrir a etapa. Figuras abrem em tamanho cheio.</p>
      </div>
      {pend}
      <h2>Índice das etapas</h2>
      <table>
        <thead><tr><th>Etapa</th><th>Nome</th><th>Situação</th></tr></thead>
        <tbody>{idx_rows}</tbody>
      </table>
      {chart_block}
      <h2>Metadados</h2>
      {_html_kv([
          ("Projeto", cfg.get("project_name") or "pam50_notebooks"),
          ("Classes", ", ".join(cfg.get("class_names") or [])),
          ("Seed", cfg.get("seed") or 42),
          ("PDF irmão", "LAUDO_PIPELINE.pdf no mesmo diretório"),
      ])}
    </section>
    """

    notes = "".join(f"<li>{_e(n)}</li>" for n in _LAUDO_NOTES)
    notas_panel = f"""
    <section class="panel" id="p-notas" role="tabpanel" aria-labelledby="t-notas" hidden>
      <h2>Notas de leitura</h2>
      <ol class="notes">{notes}</ol>
    </section>
    """

    stage_panels = "".join(_stage_panel(s) for s in stages)
    payload = json.dumps({"f1": f1_data, "folds": fold_data}, ensure_ascii=False)

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Laudo do pipeline PAM50</title>
  <style>{_LAUDO_CSS}</style>
</head>
<body>
  <div class="wrap">
    <h1>Laudo do pipeline PAM50</h1>
    <p class="lede">
      Classificação de subtipos moleculares PAM50 (5 classes) em tiles de histopatologia
      H&amp;E do TCGA-BRCA (sítios A2 e E2). Quatro CNNs ImageNet mais o Phikon como
      comparador congelado. Ficheiro autônomo — sem servidor, sem internet.
    </p>
    <div class="tabs" role="tablist" aria-label="Seções">{"".join(tabs)}</div>
    {visao}
    {stage_panels}
    {notas_panel}
    <p class="foot">Gerado por lib/laudo.py — etapa 10 · {_e(when)} · {n_ok}/{n_all} etapas com artefacto.</p>
  </div>
  <div class="lb" id="lb" hidden>
    <button type="button" class="lb-x" id="lb-x" aria-label="Fechar">×</button>
    <img id="lb-img" alt="">
    <p id="lb-cap"></p>
  </div>
  <script type="application/json" id="chart-data">{payload}</script>
  <script>
    (function () {{
      var tabs = document.querySelectorAll(".tab");
      var panels = document.querySelectorAll(".panel");
      function show(id) {{
        tabs.forEach(function (t) {{
          var on = t.getAttribute("aria-controls") === id;
          t.setAttribute("aria-selected", on ? "true" : "false");
        }});
        panels.forEach(function (p) {{
          var on = p.id === id;
          p.classList.toggle("active", on);
          if (on) p.removeAttribute("hidden");
          else p.setAttribute("hidden", "");
        }});
        if (id === "p-visao") {{ drawF1(); drawFolds(); }}
        history.replaceState(null, "", "#" + id.replace("p-", ""));
      }}
      tabs.forEach(function (t) {{
        t.addEventListener("click", function () {{ show(t.getAttribute("aria-controls")); }});
      }});
      document.querySelectorAll(".idx-row").forEach(function (row) {{
        row.addEventListener("click", function () {{ show(row.getAttribute("data-target")); }});
      }});
      var hash = (location.hash || "#visao").slice(1);
      var el = document.getElementById("p-" + hash);
      if (el) show(el.id);

      document.querySelectorAll("select[data-filter]").forEach(function (sel) {{
        sel.addEventListener("change", function () {{
          var table = document.getElementById(sel.getAttribute("data-filter"));
          if (!table) return;
          var val = sel.value;
          table.querySelectorAll("tbody tr").forEach(function (tr) {{
            var cell = tr.cells[0] ? tr.cells[0].textContent : "";
            tr.style.display = (!val || cell === val) ? "" : "none";
          }});
        }});
      }});

      var lb = document.getElementById("lb");
      var lbImg = document.getElementById("lb-img");
      var lbCap = document.getElementById("lb-cap");
      function closeLb() {{ lb.classList.remove("open"); lb.hidden = true; }}
      document.querySelectorAll(".fig img").forEach(function (img) {{
        img.addEventListener("click", function () {{
          lbImg.src = img.src;
          lbCap.textContent = img.getAttribute("data-cap") || "";
          lb.hidden = false;
          lb.classList.add("open");
        }});
      }});
      document.getElementById("lb-x").addEventListener("click", closeLb);
      lb.addEventListener("click", function (ev) {{ if (ev.target === lb) closeLb(); }});
      document.addEventListener("keydown", function (ev) {{ if (ev.key === "Escape") closeLb(); }});

      function tooltip(host) {{
        var el = document.createElement("div");
        el.className = "tip";
        host.appendChild(el);
        return {{
          show: function (x, y, html) {{
            el.innerHTML = html;
            el.style.display = "block";
            el.style.left = Math.min(x + 12, host.clientWidth - el.offsetWidth - 8) + "px";
            el.style.top = Math.max(4, y - 28) + "px";
          }},
          hide: function () {{ el.style.display = "none"; }}
        }};
      }}
      function svgEl(tag, attrs) {{
        var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
        Object.keys(attrs).forEach(function (k) {{ e.setAttribute(k, attrs[k]); }});
        return e;
      }}
      var data = {{}};
      try {{ data = JSON.parse(document.getElementById("chart-data").textContent); }} catch (e) {{ data = {{}}; }}
      var f1Drawn = false, foldsDrawn = false;
      var palette = ["#6ea8ff", "#3ecf8e", "#c4a35a", "#e6b450", "#f07178", "#9aa3b2", "#7aa2f7", "#c3e88d"];

      function drawF1() {{
        if (f1Drawn) return;
        var rows = data.f1 || [];
        var host = document.getElementById("f1-wrap");
        if (!host || !rows.length) return;
        f1Drawn = true;
        var W = 720, H = 280, L = 44, R = 16, T = 12, B = 64;
        var svg = svgEl("svg", {{ viewBox: "0 0 " + W + " " + H, width: "100%", height: String(H) }});
        host.innerHTML = "";
        host.appendChild(svg);
        var tip = tooltip(host);
        var ymax = Math.max(1, Math.ceil((Math.max.apply(null, rows.map(function (r) {{ return r.hi || r.f1; }})) + 0.05) * 10) / 10);
        var n = rows.length, iw = W - L - R, ih = H - T - B, bw = iw / n * 0.55;
        for (var i = 0; i <= 4; i++) {{
          var y = T + ih * (1 - i / 4);
          svg.appendChild(svgEl("line", {{ x1: L, x2: W - R, y1: y, y2: y, stroke: "#1e2430" }}));
          var lb = svgEl("text", {{ x: L - 6, y: y + 4, "text-anchor": "end", fill: "#6d7686", "font-size": "10" }});
          lb.textContent = (ymax * (1 - i / 4)).toFixed(2);
          svg.appendChild(lb);
        }}
        rows.forEach(function (r, i) {{
          var x = L + (iw / n) * i + (iw / n - bw) / 2;
          var h = (r.f1 / ymax) * ih;
          var y = T + ih - h;
          var rect = svgEl("rect", {{ x: x, y: y, width: bw, height: Math.max(h, 1), fill: palette[i % palette.length] }});
          var html = "<b>" + r.name + "</b> · F1 " + r.f1.toFixed(3);
          if (r.lo != null && r.hi != null) html += "<br>IC " + r.lo.toFixed(3) + "–" + r.hi.toFixed(3);
          rect.addEventListener("mouseenter", function (ev) {{ tip.show(ev.offsetX, ev.offsetY, html); }});
          rect.addEventListener("mousemove", function (ev) {{ tip.show(ev.offsetX, ev.offsetY, html); }});
          rect.addEventListener("mouseleave", function () {{ tip.hide(); }});
          svg.appendChild(rect);
          if (r.lo != null && r.hi != null) {{
            var yLo = T + ih - (r.lo / ymax) * ih;
            var yHi = T + ih - (r.hi / ymax) * ih;
            var cx = x + bw / 2;
            svg.appendChild(svgEl("line", {{ x1: cx, x2: cx, y1: yHi, y2: yLo, stroke: "#e8eaef", "stroke-width": "1.4" }}));
            svg.appendChild(svgEl("line", {{ x1: cx - 4, x2: cx + 4, y1: yHi, y2: yHi, stroke: "#e8eaef", "stroke-width": "1.4" }}));
            svg.appendChild(svgEl("line", {{ x1: cx - 4, x2: cx + 4, y1: yLo, y2: yLo, stroke: "#e8eaef", "stroke-width": "1.4" }}));
          }}
          var lab = svgEl("text", {{ x: x + bw / 2, y: H - 10, "text-anchor": "middle", fill: "#9aa3b2", "font-size": "11" }});
          lab.textContent = r.name;
          svg.appendChild(lab);
        }});
      }}

      function drawFolds() {{
        if (foldsDrawn) return;
        var rows = data.folds || [];
        var host = document.getElementById("folds-wrap");
        if (!host || !rows.length) return;
        foldsDrawn = true;
        var series = [
          {{ name: "Treino", c: "#6ea8ff", key: "train" }},
          {{ name: "Validação", c: "#e6b450", key: "val" }},
          {{ name: "Teste", c: "#7d8799", key: "test" }}
        ];
        var W = 720, H = 260, L = 40, R = 16, T = 12, B = 36;
        var svg = svgEl("svg", {{ viewBox: "0 0 " + W + " " + H, width: "100%", height: String(H) }});
        host.innerHTML = "";
        host.appendChild(svg);
        var tip = tooltip(host);
        var ymax = 0;
        rows.forEach(function (r) {{ ymax = Math.max(ymax, r.train + r.val + r.test); }});
        ymax = Math.max(10, Math.ceil(ymax / 10) * 10);
        var n = rows.length, iw = W - L - R, ih = H - T - B, bw = iw / n * 0.62;
        for (var i = 0; i <= 4; i++) {{
          var y = T + ih * (1 - i / 4);
          svg.appendChild(svgEl("line", {{ x1: L, x2: W - R, y1: y, y2: y, stroke: "#1e2430" }}));
          var lb = svgEl("text", {{ x: L - 6, y: y + 4, "text-anchor": "end", fill: "#6d7686", "font-size": "10" }});
          lb.textContent = String(Math.round(ymax * (1 - i / 4)));
          svg.appendChild(lb);
        }}
        rows.forEach(function (r, i) {{
          var x = L + (iw / n) * i + (iw / n - bw) / 2;
          var yBase = T + ih, acc = 0;
          series.forEach(function (s) {{
            var h = (r[s.key] / ymax) * ih;
            var y = yBase - acc - h;
            var rect = svgEl("rect", {{ x: x, y: y, width: bw, height: h, fill: s.c }});
            var html = "<b>Fold " + r.fold + "</b> · " + s.name + ": " + r[s.key];
            rect.addEventListener("mouseenter", function (ev) {{ tip.show(ev.offsetX, ev.offsetY, html); }});
            rect.addEventListener("mousemove", function (ev) {{ tip.show(ev.offsetX, ev.offsetY, html); }});
            rect.addEventListener("mouseleave", function () {{ tip.hide(); }});
            svg.appendChild(rect);
            acc += h;
          }});
          var cl = svgEl("text", {{ x: x + bw / 2, y: H - 10, "text-anchor": "middle", fill: "#9aa3b2", "font-size": "12" }});
          cl.textContent = "Fold " + r.fold;
          svg.appendChild(cl);
        }});
        var legend = document.createElement("div");
        legend.className = "legend";
        series.forEach(function (s) {{
          legend.innerHTML += "<span><i style='background:" + s.c + "'></i>" + s.name + "</span>";
        }});
        host.appendChild(legend);
      }}

      drawF1();
      drawFolds();
    }})();
  </script>
</body>
</html>
"""
    dest.write_text(html_doc, encoding="utf-8")
    return dest


def run_laudo(cfg: Cfg) -> Cfg:
    """Monta PDF e HTML. Célula sem artefacto = 'não executada'.

    Saídas: results/relatorios/LAUDO_PIPELINE.pdf e LAUDO_PIPELINE.html
    """
    results = project_root() / "results"
    dest_pdf = results / "relatorios" / "LAUDO_PIPELINE.pdf"
    dest_html = results / "relatorios" / "LAUDO_PIPELINE.html"
    if not results.is_dir():
        raise FileNotFoundError(
            f"{results} não existe. Rode ao menos os notebooks 00 e 01 antes do laudo."
        )
    stages = collect_stages(results, cfg)
    build_pdf(cfg, stages, dest_pdf)
    build_html(cfg, stages, dest_html)
    executed = [s["id"] for s in stages if s["ok"]]
    missing = [s["id"] for s in stages if not s["ok"]]

    print("=" * 64)
    print("10 - LAUDO DO PIPELINE")
    print("=" * 64)
    for s in stages:
        mark = "ok " if s["ok"] else "NAO"
        print(f"  [{mark}] etapa {s['id']} — {s['title']}")
    print(f"\nExecutadas : {len(executed)}/{len(stages)}")
    if missing:
        print(f"Pendentes  : {', '.join(missing)}")
    print(f"PDF        : {dest_pdf}")
    print(f"HTML       : {dest_html}")
    print("=" * 64)
    return {
        "ok": True,
        "status": "ok",
        "stage": "10",
        "pdf_path": str(dest_pdf),
        "html_path": str(dest_html),
        "n_stages": len(stages),
        "stages_executed": executed,
        "stages_missing": missing,
        "size_kb": round(dest_pdf.stat().st_size / 1024.0, 1) if dest_pdf.is_file() else None,
        "html_size_kb": round(dest_html.stat().st_size / 1024.0, 1) if dest_html.is_file() else None,
    }
