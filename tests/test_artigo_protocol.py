"""Conferências do protocolo do artigo. Não treina a coorte real e não lê F1 de teste antigo."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from lib.artigo.aggregators import (
    EarlyStop,
    run_aggregator,
    tiles_for_step,
)
from lib.artigo.attention import review_sample, top_tiles
from lib.artigo.cnn import apply_train_mode, assert_train_mode, choose_epoch, epoch_loss
from lib.artigo.features import FeatureStore, l2_normalize
from lib.artigo.io import open_run, write_once
from lib.artigo.manifest import hash_tiles, read_qc_frame, relative_tile_path
from lib.artigo.metrics import average_seeds, macro_f1, summarize_model
from lib.artigo.permutation import p_value, permutation_output_name, permute_labels, run_permutation
from lib.artigo.protocol import (
    ProtocolError,
    assert_locked,
    load_artigo_cfg,
    public_export_blockers,
    round_half_up,
    safe_log,
    scientific_hash,
)
from lib.artigo.robustness import mcnemar_family, robustness_pairs
from lib.artigo.sensitivity import SliceStore, apply_tumor_threshold, load_youden, restrict_splits
from lib.artigo.splits import make_repeated_splits, patient_table
from lib.common import project_root


def _cohort(n_per_stratum: int = 4, n_tiles: int = 6, dim: int = 8):
    rows = []
    arrays = {}
    index = {}
    rng = np.random.default_rng(0)
    number = 0
    for class_index in range(5):
        for site in ("A2", "E2"):
            for _ in range(n_per_stratum):
                pid = f"P{number:03d}"
                number += 1
                matrix = rng.normal(size=(n_tiles, dim)).astype(np.float32)
                matrix[:, class_index] += 1.5
                arrays[pid] = matrix
                index[pid] = [f"{pid}/t{j}.jpg" for j in range(n_tiles)]
                for tile in index[pid]:
                    rows.append(
                        {
                            "patient_id": pid,
                            "slide_id": pid + "-slide",
                            "site": site,
                            "tile_path": tile,
                            "tissue_fraction": 0.91,
                            "pam50": ["BRCA.Basal", "BRCA.Her2", "BRCA.LumA", "BRCA.LumB", "BRCA.Normal"][class_index],
                            "label_idx": class_index,
                        }
                    )
    tiles = pd.DataFrame(rows)
    patients = patient_table(tiles)
    store = FeatureStore(arrays=arrays, index=index, expected_dim=dim)
    return patients, store


class ProtocolTests(unittest.TestCase):
    def test_yaml_esta_travado(self):
        cfg = load_artigo_cfg()
        assert_locked(cfg)
        self.assertEqual(cfg["extractors"]["primary"], ["phikon", "uni"])
        self.assertFalse(cfg["extractors"]["phikon_v2"]["enabled"])
        self.assertFalse(cfg["universe"]["tumor_filter"])
        self.assertEqual(len(robustness_pairs()), 12)

    def test_yaml_alterado_aborta(self):
        cfg = load_artigo_cfg()
        cfg["splits"]["seeds"] = [1, 2, 3]
        with self.assertRaises(ProtocolError):
            assert_locked(cfg)

    def test_hash_cientifico_ignora_runtime_e_ve_a_taxa(self):
        cfg = load_artigo_cfg()
        base = scientific_hash(cfg)
        cfg["runtime"]["num_workers"] = 7
        self.assertEqual(scientific_hash(cfg), base)
        cfg["cnn"]["lr"]["finetune"] = 1.0e-4
        self.assertNotEqual(scientific_hash(cfg), base)

    def test_arredondamento_e_log_de_treino(self):
        self.assertEqual(round_half_up(2.5), 3)
        self.assertEqual(round_half_up(2.2), 2)
        with self.assertRaises(ProtocolError):
            safe_log("f1 de teste 0.33")
        safe_log("epoca 1 perda_treino 0.100000 perda_val 0.200000")

    def test_escrita_nao_sobrescreve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            write_once(path, "um")
            with self.assertRaises(ProtocolError):
                write_once(path, "dois")
            cfg = load_artigo_cfg()
            cfg["paths"]["artigo_root"] = str(Path(tmp) / "runs")
            first = open_run(cfg)
            again = open_run(cfg, resume=first)
            self.assertEqual(first, again)
            cfg["cnn"]["weight_decay"] = 0.9
            with self.assertRaises(ProtocolError):
                open_run(cfg, resume=first)

    def test_caminho_relativo_e_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile = root / "A2" / "t.jpg"
            tile.parent.mkdir()
            tile.write_bytes(b"jpeg-falso")
            self.assertEqual(relative_tile_path(str(tile), root), "A2/t.jpg")
            with self.assertRaises(ProtocolError):
                relative_tile_path(str(tile), root / "outro")
            hashed = hash_tiles(pd.DataFrame({"tile_path": ["A2/t.jpg"]}), root)
            self.assertEqual(len(hashed.loc[0, "file_sha256"]), 64)
            self.assertGreater(int(hashed.loc[0, "file_size"]), 0)

    def test_particao_sintetica_nao_vaza(self):
        patients, _store = _cohort()
        spec = make_repeated_splits(
            patients,
            outer_folds=2,
            inner_folds=2,
            seeds=[7],
            allow_fallback=False,
        )
        seen = []
        for fold in spec["repetitions"][0]["folds"]:
            self.assertEqual(len(fold["test"]), 20)
            seen.extend(fold["test"])
            for inner in fold["inner"]:
                self.assertFalse(set(inner["train"]) & set(fold["test"]))
                self.assertFalse(set(inner["val"]) & set(fold["test"]))
        self.assertEqual(len(seen), len(set(seen)))

    def test_coorte_real_fecha_38_por_fold(self):
        cfg = load_artigo_cfg()
        frame = read_qc_frame(cfg)
        from lib.artigo.manifest import assert_universe

        summary = assert_universe(frame, cfg)
        self.assertEqual(summary["n_tiles"], 382436)
        self.assertEqual(summary["n_patients"], 190)
        patients = patient_table(frame)
        spec = make_repeated_splits(
            patients,
            outer_folds=5,
            inner_folds=3,
            seeds=list(cfg["splits"]["seeds"]),
            allow_fallback=False,
        )
        for rep in spec["repetitions"]:
            self.assertEqual(rep["stratify"], "pam50_site")
            tests = []
            for fold in rep["folds"]:
                self.assertEqual(len(fold["test"]), 38)
                self.assertEqual(fold["inner_stratify"], "pam50_site")
                tests.extend(fold["test"])
            self.assertEqual(len(tests), 190)

    def test_agregadores_nao_leem_o_teste_para_escolher(self):
        patients, store = _cohort()
        spec = make_repeated_splits(
            patients, outer_folds=2, inner_folds=2, seeds=[7], allow_fallback=False
        )
        cfg = load_artigo_cfg()
        cfg["aggregators"]["patience"] = 1
        cfg["aggregators"]["abmil"]["max_tiles_train"] = 2
        cfg["aggregators"]["accum_patients"] = 4
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            trace = []
            run_aggregator(
                cfg=cfg,
                family="logreg",
                extractor="phikon",
                store=store,
                patients=patients,
                splits=spec,
                out_dir=out,
                grid=[{"C": 1.0}],
            )
            run_aggregator(
                cfg=cfg,
                family="abmil",
                extractor="phikon",
                store=store,
                patients=patients,
                splits=spec,
                out_dir=out,
                grid=[{"lr": 1.0e-3, "weight_decay": 0.0, "dropout": 0.0, "attn_dim": 8}],
                trace=trace,
                max_epochs=1,
                init_seeds_refit=2,
            )
            oof = pd.read_csv(out / "phikon_logreg" / "seed7_fold0.csv")
            selection = json.loads((out / "phikon_logreg" / "seed7_fold0.selection.json").read_text(encoding="utf-8"))
            train_ids = set(selection["train_patients"])
            held = set(selection["heldout_patients"])
            self.assertFalse(train_ids & held)
            self.assertEqual(int(selection["scaler_n_samples"]), len(train_ids))
            self.assertEqual(set(oof["patient_id"]), held)
            self.assertTrue(all(n <= 2 for phase, n, _pid in trace if phase == "train"))
            self.assertTrue(all(n == 6 for phase, n, _pid in trace if phase == "eval"))
            self.assertTrue(any(phase == "eval" for phase, _n, _pid in trace))
            averaged = average_seeds(pd.concat(
                [pd.read_csv(path) for path in (out / "phikon_abmil").glob("seed*_fold*.csv") if not path.stem.endswith("_inits")],
                ignore_index=True,
            ))
            self.assertEqual(len(averaged), len(patients))
            row, _table = summarize_model(
                pd.concat(
                    [pd.read_csv(path) for path in (out / "phikon_logreg").glob("seed*_fold*.csv")],
                    ignore_index=True,
                ),
                bootstrap_n=30,
                seed=1,
                support={},
            )
            self.assertIn("f1_macro", row)
            self.assertLessEqual(row["f1_ic_inf"], row["f1_macro"] + 1e-9)

    def test_permutacao_pontua_o_rotulo_embaralhado(self):
        patients, store = _cohort()
        cfg = load_artigo_cfg()
        cfg["aggregators"]["patience"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            frame = run_permutation(
                cfg=cfg,
                patients=patients,
                store=store,
                observed=0.2,
                out_dir=Path(tmp),
                family="logreg",
                extractor="phikon",
                n=1,
                exploratory=True,
                grid=[{"C": 1.0}],
                outer_folds=2,
                inner_folds=2,
                split_seeds=[7],
                allow_fallback=True,
            )
            self.assertTrue((Path(tmp) / "permutacao_exploratoria.csv").is_file())
        self.assertEqual(frame["rotulo"].iloc[0], "permutado")
        self.assertGreater(float(frame["p"].iloc[0]), 0.0)
        self.assertLessEqual(float(frame["p"].iloc[0]), 1.0)
        shuffled = permute_labels(patients, np.random.default_rng(1))
        self.assertEqual(sorted(shuffled["label_idx"]), sorted(patients["label_idx"]))
        self.assertFalse(np.array_equal(shuffled["label_idx"], patients["label_idx"]))
        self.assertEqual(p_value(0.5, [0.1, 0.6]), 2 / 3)
        self.assertEqual(permutation_output_name(1000, exploratory=False), "permutacao.csv")
        with self.assertRaises(ProtocolError):
            permutation_output_name(2, exploratory=False)

    def test_amostra_cega_e_limiar_tumoral(self):
        frame = pd.DataFrame(
            {
                "patient_id": [f"P{i}" for i in range(10)],
                "y_true": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
                "y_pred": [0, 1, 0, 0, 1, 0, 1, 1, 2, 0],
                "confidence": np.linspace(0.9, 0.1, 10),
            }
        )
        ficha, chave = review_sample(frame, k=1, seed=1)
        self.assertEqual(list(ficha.columns), ["codigo"])
        self.assertIn("pam50", chave.columns)
        weights = np.array([0.1, 0.7, 0.2])
        top = top_tiles(weights, ["a", "b", "c"], k=2)
        self.assertEqual(list(top["tile_path"]), ["b", "c"])
        tiles = pd.DataFrame({"tile_path": ["a", "b", "c"], "patient_id": ["p1", "p1", "p2"]})
        kept, dropped = apply_tumor_threshold(tiles, pd.Series({"a": 0.99, "b": 0.2, "c": 0.1}), 0.5)
        self.assertEqual(dropped, ["p2"])
        self.assertEqual(set(kept["patient_id"]), {"p1"})
        base = FeatureStore(arrays={"p1": np.ones((3, 2), dtype=np.float32)}, index={"p1": ["a", "b", "c"]})
        sliced = SliceStore(base, {"p1": {"a", "c"}})
        self.assertEqual(sliced.load("p1").shape, (2, 2))
        spec = {
            "repetitions": [
                {
                    "seed": 1,
                    "folds": [
                        {
                            "fold": 0,
                            "train": ["p1", "p2"],
                            "test": ["p3", "p4"],
                            "inner": [{"fold": 0, "train": ["p1"], "val": ["p2"]}],
                        }
                    ],
                }
            ]
        }
        restricted = restrict_splits(spec, {"p1", "p2", "p4"})
        self.assertEqual(restricted["repetitions"][0]["folds"][0]["test"], ["p4"])
        with self.assertRaises(ProtocolError):
            restrict_splits(spec, {"p3"})
        youden = project_root() / "results" / "cascata" / "checkpoints" / "threshold.json"
        if youden.is_file():
            self.assertEqual(round(load_youden(youden), 3), 0.923)

    def test_cnn_escolhe_epoca_pela_perda_e_congela_o_tronco(self):
        self.assertEqual(choose_epoch([[0.5, 0.2, 0.4], [0.4, 0.3, 0.5]]), 2)

        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(4, 4)
                self.fc = nn.Linear(4, 5)

        model = Dummy()
        apply_train_mode(model, "frozen_head")
        assert_train_mode(model, "frozen_head")
        apply_train_mode(model, "finetune")
        assert_train_mode(model, "finetune")

        class Tiny(Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, index):
                return torch.zeros(3, 8, 8), index % 5, f"p{index}"

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3 * 8 * 8, 5)

            def forward(self, pixels):
                return self.fc(pixels.flatten(1))

        net = Net()
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        loss = epoch_loss(
            net,
            DataLoader(Tiny(), batch_size=2),
            torch.device("cpu"),
            train=True,
            optimizer=opt,
            accum=2,
        )
        self.assertGreater(loss, 0.0)
        unit = l2_normalize(np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32))
        self.assertTrue(np.allclose(np.linalg.norm(unit, axis=1), 1.0))

    def test_mcnemar_e_exportacao_publica(self):
        clean = pd.DataFrame({"patient_id": ["a", "b"], "y_true": [0, 1], "y_pred": [0, 1]})
        same = {model: clean for model in {m for m, _mode in robustness_pairs()}}
        corrupted = {(model, mode): clean for model, mode in robustness_pairs()}
        table = mcnemar_family(same, corrupted)
        self.assertEqual(len(table), 12)
        self.assertTrue((table["p_exact"] == 1).all())
        blocked = public_export_blockers(["config.yaml", "pytorch_model.bin", "metricas.csv"])
        self.assertIn("pytorch_model.bin", blocked)
        self.assertNotIn("config.yaml", blocked)
        self.assertNotIn("metricas.csv", blocked)

    def test_parada_e_f1_macro(self):
        stopper = EarlyStop(patience=1, min_delta=1e-4, min_epochs=1)
        self.assertFalse(stopper.update(1, 0.5, {"w": 1}))
        self.assertTrue(stopper.update(2, 0.8, {"w": 2}))
        self.assertEqual(stopper.best_epoch, 1)
        self.assertEqual(macro_f1([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]), 1.0)


if __name__ == "__main__":
    unittest.main()
