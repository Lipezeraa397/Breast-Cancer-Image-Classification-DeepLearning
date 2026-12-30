# PAM50 Breast Subtype Classification

Undergraduate thesis by **Filipe da Costa Budin** at UTFPR, Cornélio Procópio.

This repository contains the thesis PDF, the PAM50 training pipeline, selected result figures, and the official patient-level metrics. It is separate from the electronics portfolio at [Lipezeraa397/Poritfolio](https://github.com/Lipezeraa397/Poritfolio).

## Overview

The work classifies the five PAM50 intrinsic subtypes of breast cancer from TCGA-BRCA histology tiles: Basal, Her2, LumA, LumB, and Normal-like. The label belongs to the patient and is shared by every tile of that patient's slide.

Accuracy alone is misleading because LumA is the majority class. The official metric is patient-level macro F1 after soft voting.

## Protocol

- 190 patients and 190 slides from TCGA-BRCA sites A2 and E2
- tissue QC at 80 percent, then a tumor filter
- five-fold cross-validation stratified by subtype and site
- ImageNet CNNs and a frozen Phikon probe
- soft voting from tile softmax scores to a patient decision

## Results

Official patient-level soft-voting table:

| Model | Accuracy | Macro F1 | 95% CI |
|---|---|---|---|
| Phikon | 0.474 | 0.331 | [0.263, 0.400] |
| EfficientNet-B3 | 0.374 | 0.300 | [0.233, 0.358] |
| VGG19 | 0.484 | 0.270 | [0.222, 0.318] |
| DenseNet-161 | 0.468 | 0.258 | [0.212, 0.304] |
| ResNet-50 | 0.384 | 0.256 | [0.199, 0.312] |
| Always LumA | 0.479 | 0.130 | [0.116, 0.143] |

Phikon has the highest patient-level macro F1 in this table. VGG19 has the highest accuracy, close to the majority-class baseline. These numbers are research metrics, not a clinical claim.

The full-precision values are in [`results/TABELA_OFICIAL_PACIENTE.csv`](results/TABELA_OFICIAL_PACIENTE.csv).

![Five-fold patient split](figures/distribuicao_folds.png)

![CNN training curves across five folds](figures/01_curvas_treino.png)

![Out-of-fold test metrics](figures/03_teste_oof.png)

![Phikon patient-level confusion matrix](figures/matriz_paciente_oof_phikon.png)

## Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
├── lib/
├── notebooks/
├── scripts/
├── tests/
├── docs/
│   ├── FilipeBudin_TCC2.pdf
│   ├── NOTEBOOKS_E_LIBS.md
│   └── RELATORIO_PROJETO.md
├── figures/
└── results/
    └── TABELA_OFICIAL_PACIENTE.csv
```

`NOTEBOOKS_E_LIBS.md` and `RELATORIO_PROJETO.md` are the original Portuguese notes from the academic working copy. Notebook outputs were cleared before publication so that tile images are not redistributed inside the notebooks.

## How to run

Retraining requires the original TCGA-BRCA tiles, a CUDA GPU, and the Python environment in `requirements.txt`. The tiles, checkpoints, and large manifests are not stored in this repository.

```powershell
pip install -r requirements.txt
```

Then open the notebooks in order, starting with `notebooks/00_config_hardware.ipynb`. The thesis PDF is `docs/FilipeBudin_TCC2.pdf`.

## Limitations

- Tile images and model checkpoints are not published here.
- UNI training was incomplete in the academic report and is not part of the official table.
- The work is a research classifier. It is not a diagnostic device.

## References

- The Cancer Genome Atlas Breast Invasive Carcinoma collection (TCGA-BRCA)
- Thesis: Filipe da Costa Budin, UTFPR, *Aplicação de Métodos de Deep Learning para a Classificação de Imagens de Tumores*

## Contact

- Email: [filipebudin@gmail.com](mailto:filipebudin@gmail.com)
- GitHub: [github.com/Lipezeraa397](https://github.com/Lipezeraa397)

## License

Code and original documentation are released under the [MIT License](LICENSE). TCGA data keep their own terms of use.
