# Relatório do Projeto PAM50

Classificação dos subtipos intrínsecos PAM50 de câncer de mama a partir de tiles histológicos do TCGA-BRCA, sítios A2 e E2. Este texto junta o desenho do estudo, o que está gravado em disco e as métricas já obtidas. Os números vêm dos CSV e JSON do pipeline. O F1 e a acurácia aparecem com três casas decimais; o ficheiro citado guarda a precisão completa.

Data desta compilação: 21 de dezembro de 2026. A versão anterior deste relatório é de 22 de novembro de 2026. Os treinos oficiais das etapas 04 e 05 foram medidos no AMD Ryzen 9 9900X com NVIDIA GeForce GTX 1080. O perfil detetado neste portátil (`results/hardware_profile.json`) é outro: i7-13650HX com RTX 4050 de 6 GB. Esse perfil descreve a máquina atual e não substitui os relatórios de hardware dos treinos oficiais.

Há dois contratos no repositório. O contrato do TCC está em `configs/default.yaml` e produziu a tabela oficial. O contrato do artigo está em `configs/artigo.yaml`, travado em 22 de novembro de 2026, e ainda não tem métrica de classificação.

## 1. Estado atual do projeto

A tabela oficial continua a ser o OOF de cinco folds das quatro CNNs ImageNet e do probe Phikon, com voto mole, 190 pacientes e 43.194 tiles. O maior F1-macro de paciente é o do Phikon: **0,331** (IC 95% 0,263–0,400).

| Bloco | O que existe hoje | Métrica de classificação |
|---|---|---|
| QC, split, filtro tumoral | Completos. 190 pacientes, 382.436 tiles de QC, 43.194 tiles no universo `tumor_f5` | Filtro BCSS: AUC de teste 0,982, F1 0,925 |
| Quatro CNNs, 5 folds × 40 épocas | `best.pt`, `last.pt`, épocas e `predicoes_tile_oof.csv` | F1-macro de paciente entre 0,256 e 0,300 |
| Phikon, 5 folds × 40 épocas | Os mesmos artefactos, receita antiga (`Linear(768 → 5)`, cabeça CLS) | F1-macro de paciente **0,331** |
| UNI v1 | Fold 0 fechado em 10 épocas, com teste. Fold 1 tem 10 épocas, `best.pt` e `last.pt`, sem CSV de teste. Folds 2–4 ausentes | Fold 0: F1 de paciente 0,339 em 38 pacientes. Sem OOF |
| MIL do apêndice | OOF nos universos filtrado e QC, mais ablação de desbalanceamento | F1 0,246 e 0,241 no protocolo do apêndice |
| Reagregação sem retreino | `results/fast_eval/` | Melhor fusão: 0,334 |
| Época de maior F1 de treino | `results/eval_treino_best/` nas quatro CNNs | F1 de paciente entre 0,235 e 0,278 |
| Receita nova do YAML | Código e config prontos. Notebook 14 interrompido no Phikon | Sem OOF da receita nova |
| Protocolo do artigo | Código em `lib/artigo/`, hashes dos 382.436 tiles, splits das sementes 42, 46 e 47 | Corrida `20261122_140634` parou no arranque da ResNet-50. Sem `metricas.csv` |

O que mudou desde a compilação de 22 de novembro, e o que já estava no código sem ter reescrito a tabela oficial:

- `configs/default.yaml` passou a declarar logit adjustment, sampler por paciente, fundo estocástico só no treino, cabeça `cls_mean` nos probes, cosseno com duas épocas de aquecimento, soup de três checkpoints e agregação `topk_ptumor`. Os `best.pt` oficiais continuam os da receita antiga: o `run_config.json` do Phikon, fold 0, ainda regista perfil `r9_9900x_gtx1080`, universo `tumor_f5` e `weight_decay` 0,03. Não há `soup.pt` em `results/checkpoints/`.
- O notebook 14 (`14_f1_paciente.ipynb`) existe para retreinar essa receita. A célula do Phikon, com `FORCE = True`, parou em `KeyboardInterrupt` no arranque do DataLoader. O `train_summary.json` oficial do Phikon, fold 0, continua com `best_epoch` 31 e 40 épocas.
- Os notebooks 15 e 16 existem. O 15 já gravou a avaliação da época de maior F1 de treino. O 16 está travado na ResNet-50 e não extrai Phikon nem UNI.
- O protocolo do artigo (`lib/artigo/`, `scripts/run_artigo.py`, `configs/artigo.yaml`) foi acrescentado ao lado do pipeline do TCC. A corrida de 22 de novembro gravou ambiente, manifesto, hashes, splits, checklist e limitações. O log `resnet50.log` termina em `resnet50 finetune semente 42 fold 0 curva 0`.
- `NOTEBOOKS_E_LIBS.md` ainda descreve o contrato antigo (voto mole, scheduler `CosineAnnealingWarmRestarts`) e não documenta os notebooks 14, 15 e 16. A tabela oficial deste relatório segue os CSV gravados, não o YAML atual.

## 2. O que o projeto mede

O rótulo é o subtipo PAM50 do paciente. Ele vale para todos os tiles da lâmina desse paciente. As cinco classes, na ordem usada pelas matrizes, são:

| Índice | Classe | Pacientes | Tiles depois do QC | Tiles no universo de treino |
|---:|---|---:|---:|---:|
| 0 | Basal | 38 | 72.923 | 5.286 |
| 1 | Her2 | 12 | 27.212 | 3.059 |
| 2 | LumA | 91 | 185.302 | 25.204 |
| 3 | LumB | 30 | 64.085 | 7.448 |
| 4 | Normal | 19 | 32.914 | 2.197 |
| | Total | 190 | 382.436 | 43.194 |

LumA sozinha é 47,9% dos pacientes (91/190) e 58,4% dos tiles do universo de treino (25.204/43.194). Her2 tem 12 pacientes. Normal tem 19. Qualquer acurácia perto de 0,48 pode ser o efeito de prever quase sempre LumA. Por isso a métrica do escrito é o **F1-macro no paciente** (`metric_queen: f1_macro_patient`): a média não ponderada do F1 das cinco classes, depois de transformar as predições de tile numa decisão por paciente.

O contrato que produziu a tabela oficial está nos sidecars de `results/checkpoints/`:

- semente 42;
- split por `patient_id`, validação cruzada de 5 folds estratificada por PAM50 e sítio;
- cada paciente entra no teste de exatamente um fold;
- QC de tecido de pelo menos 80%;
- filtro tumoral com limiar de Youden;
- 40 épocas, sem early stopping nas CNNs e no Phikon;
- o `best.pt` é a época de maior F1-macro de paciente na validação daquele fold;
- a decisão oficial do paciente é o voto mole: média das softmax dos tiles e argmax;
- as predições de teste dos cinco folds, concatenadas, formam a estimativa out-of-fold (OOF) da coorte inteira.

O intervalo de 95% do F1-macro é o percentil 2,5–97,5 de 1.000 reamostras de pacientes.

## 3. Distribuição do dataset

A coorte tem **190 pacientes**, **190 lâminas** e **482.958 tiles** lidos. Depois do QC de tecido ficam 382.436 tiles. Depois do filtro tumoral ficam 43.194 tiles, ainda com os mesmos 190 pacientes. Cada paciente tem uma lâmina. Fontes: `results/manifests/tiles_manifest.csv`, `tiles_manifest_qc.csv`, `tiles_manifest_tumor.csv`, `qc/qc_by_label.csv`, `qc/qc_by_site.csv`, `qc/qc_by_slide.csv`, `folds_by_label.csv` e `split_holdout.csv`.

### 3.1 Pacientes por classe e sítio

| Classe | A2 | E2 | Total | % dos pacientes |
|---|---:|---:|---:|---:|
| LumA | 44 | 47 | 91 | 47,89% |
| Basal | 23 | 15 | 38 | 20,00% |
| LumB | 19 | 11 | 30 | 15,79% |
| Normal | 7 | 12 | 19 | 10,00% |
| Her2 | 7 | 5 | 12 | 6,32% |
| Total | 100 | 90 | 190 | 100% |

A2 tem 52,63% dos pacientes e E2 tem 47,37%. LumA é 7,6 vezes Her2 (91/12) e 4,8 vezes Normal (91/19). Essa assimetria é a mesma nos três universos, porque o QC e o filtro não retiram paciente.

### 3.2 Tiles por classe e sítio

Tiles lidos, antes do QC:

| Classe | A2 | E2 | Total | % dos tiles |
|---|---:|---:|---:|---:|
| LumA | 125.678 | 110.873 | 236.551 | 48,98% |
| Basal | 51.619 | 40.080 | 91.699 | 18,99% |
| LumB | 52.512 | 28.174 | 80.686 | 16,71% |
| Normal | 21.169 | 20.512 | 41.681 | 8,63% |
| Her2 | 17.860 | 14.481 | 32.341 | 6,70% |
| Total | 268.838 | 214.120 | 482.958 | 100% |

Tiles mantidos pelo QC (≥ 80% de tecido):

| Classe | A2 | E2 | Total | % dos tiles | % mantida da classe |
|---|---:|---:|---:|---:|---:|
| LumA | 101.345 | 83.957 | 185.302 | 48,45% | 78,33% |
| Basal | 41.114 | 31.809 | 72.923 | 19,07% | 79,52% |
| LumB | 43.152 | 20.933 | 64.085 | 16,76% | 79,43% |
| Normal | 18.213 | 14.701 | 32.914 | 8,61% | 78,97% |
| Her2 | 14.913 | 12.299 | 27.212 | 7,12% | 84,14% |
| Total | 218.737 | 163.699 | 382.436 | 100% | 79,19% |

Tiles do universo oficial de treino, `tumor_f5`:

| Classe | A2 | E2 | Total | % dos tiles | % do QC da classe |
|---|---:|---:|---:|---:|---:|
| LumA | 13.259 | 11.945 | 25.204 | 58,35% | 13,60% |
| LumB | 5.073 | 2.375 | 7.448 | 17,24% | 11,62% |
| Basal | 2.772 | 2.514 | 5.286 | 12,24% | 7,25% |
| Her2 | 951 | 2.108 | 3.059 | 7,08% | 11,24% |
| Normal | 1.213 | 984 | 2.197 | 5,09% | 6,67% |
| Total | 23.268 | 19.926 | 43.194 | 100% | 11,29% |

O filtro tumoral concentra ainda mais o universo em LumA: a classe passa de 48,45% dos tiles de QC para 58,35% dos tiles de treino. Normal cai de 8,61% para 5,09%. Dos 43.194 tiles, 41.122 passaram o Youden e 2.072 voltaram pela regra do saco vazio: 1.541 de `TCGA-E2-A1LE` (Her2), 426 de `TCGA-E2-A1L7` (Normal) e 105 de `TCGA-E2-A15I` (Normal).

### 3.3 Tiles por paciente

No QC, cada paciente contribui com pelo menos 105 tiles. A mediana é 1.824 e a média é 2.013. No universo tumoral a mediana cai para 96 e a média para 227. Há paciente com um único tile tumoral.

| Universo | Mínimo | P25 | Mediana | Média | P75 | Máximo |
|---|---:|---:|---:|---:|---:|---:|
| Lidos | 482 | 1.688 | 2.456 | 2.542 | 3.303 | 5.703 |
| QC | 105 | 1.167 | 1.824 | 2.013 | 2.689 | 5.107 |
| `tumor_f5` | 1 | 31 | 96 | 227 | 281 | 1.735 |

Tiles de QC por paciente, por classe:

| Classe | Pacientes | Mínimo | Mediana | Média | Máximo |
|---|---:|---:|---:|---:|---:|
| Basal | 38 | 427 | 1.580 | 1.919 | 4.530 |
| Her2 | 12 | 669 | 2.165 | 2.268 | 4.180 |
| LumA | 91 | 267 | 2.079 | 2.036 | 5.107 |
| LumB | 30 | 578 | 1.887 | 2.136 | 5.031 |
| Normal | 19 | 105 | 1.610 | 1.732 | 4.091 |

Tiles de `tumor_f5` por paciente, por classe:

| Classe | Pacientes | Mínimo | Mediana | Média | Máximo |
|---|---:|---:|---:|---:|---:|
| Basal | 38 | 1 | 53 | 139 | 1.170 |
| Her2 | 12 | 5 | 54 | 255 | 1.541 |
| LumA | 91 | 1 | 113 | 277 | 1.735 |
| LumB | 30 | 1 | 136 | 248 | 1.343 |
| Normal | 19 | 4 | 61 | 116 | 426 |

No QC, A2 tem mediana de 2.046 tiles por paciente (mínimo 267, máximo 5.107) e E2 tem mediana de 1.682 (mínimo 105, máximo 4.423).

### 3.4 Distribuição nos folds oficiais

Cada fold de teste tem 38 pacientes. A estratificação PAM50 × sítio reparte as classes assim (`folds_by_label.csv`):

| Fold | Basal | Her2 | LumA | LumB | Normal | Teste |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 2 | 19 | 6 | 3 | 38 |
| 1 | 8 | 2 | 18 | 6 | 4 | 38 |
| 2 | 7 | 3 | 18 | 6 | 4 | 38 |
| 3 | 8 | 2 | 18 | 6 | 4 | 38 |
| 4 | 7 | 3 | 18 | 6 | 4 | 38 |

Her2 aparece com 2 ou 3 pacientes em cada teste. Normal aparece com 3 ou 4. LumA fica entre 18 e 19. A validação de cada fold cobre as cinco classes; o menor fold de validação tem 22 pacientes e o maior tem 25.

### 3.5 Hold-out 70/15/15, só para comparação

O hold-out não alimenta a tabela oficial. Fica gravado para comparar com a pipeline antiga.

| Split | Pacientes | A2 | E2 | Basal | Her2 | LumA | LumB | Normal | Tiles QC | Tiles `tumor_f5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Treino | 127 | 67 | 60 | 26 | 7 | 62 | 20 | 12 | 253.120 | 30.796 |
| Validação | 25 | 13 | 12 | 5 | 2 | 13 | 3 | 2 | 48.009 | 3.486 |
| Teste | 38 | 20 | 18 | 7 | 3 | 16 | 7 | 5 | 81.307 | 8.912 |
| Total | 190 | 100 | 90 | 38 | 12 | 91 | 30 | 19 | 382.436 | 43.194 |

No teste hold-out, Her2 tem 3 pacientes e Normal tem 5. O OOF de cinco folds usa os 12 Her2 e os 19 Normal, cada um exatamente uma vez.

## 4. De onde vêm os tiles

Os tiles já chegam recortados e normalizados por Macenko (DeepMED), em JPEG de 224 px. As tabelas clínicas são `TCGA-BRCA-A2-CLINI.csv` e `TCGA-BRCA-E2-CLINI.csv`, com os respetivos `_SLIDE.csv`. O `patient_id` sai do código TCGA no caminho (`TCGA-XX-XXXX`).

O QC (`results/manifests/qc/qc_summary.json`) abre o JPEG em rascunho de 128 px, conta pixels com luminância igual ou acima de 230 como branco e define tecido como `1 − fração de branco`. O tile fica se o tecido for pelo menos 0,80. Nenhum JPEG falhou a leitura. Nenhum paciente nem nenhuma lâmina saiu do estudo.

| Sítio | Tiles lidos | Mantidos | Percentagem |
|---|---:|---:|---:|
| A2 | 268.838 | 218.737 | 81,36% |
| E2 | 214.120 | 163.699 | 76,45% |
| Total | 482.958 | 382.436 | 79,19% |

Pacientes por classe e sítio, depois do QC:

| Classe | A2 | E2 | Total |
|---|---:|---:|---:|
| LumA | 44 | 47 | 91 |
| Basal | 23 | 15 | 38 |
| LumB | 19 | 11 | 30 |
| Normal | 7 | 12 | 19 |
| Her2 | 7 | 5 | 12 |
| Total | 100 | 90 | 190 |

Tiles mantidos por classe: Basal 79,52%, Her2 84,14%, LumA 78,33%, LumB 79,43%, Normal 78,97%.

O protocolo do artigo reutiliza este universo de QC, sem filtro tumoral, e acrescenta o SHA-256 de cada um dos 382.436 tiles (`results/artigo/tile_sha256.parquet`). O manifesto da corrida `20261122_140634` fecha com `hashes_complete: true` e `manifest_sha256` `757418dcf780c3fba78a36df1b4921953426a3ff889b9624029c40751c3fa326`.

## 5. Partição

### 5.1 Partição oficial do TCC

`results/manifests/split_summary.json`. A unidade da partição é o paciente. `StratifiedGroupKFold` faz cinco folds estratificados por PAM50 e sítio. Dentro do treino de cada fold, cerca de 15% dos pacientes vão para validação, estrato a estrato, e as cinco classes permanecem na validação. Nenhum paciente aparece em dois conjuntos ao mesmo tempo. Cada paciente é teste em exatamente um fold. Há também um hold-out 70/15/15 gravado à parte, usado só como comparação com a pipeline antiga. O protocolo que alimenta o treino e a tabela oficial é a validação cruzada.

| Fold | Treino | Validação | Teste |
|---|---:|---:|---:|
| 0 | 129 | 23 | 38 |
| 1 | 130 | 22 | 38 |
| 2 | 128 | 24 | 38 |
| 3 | 127 | 25 | 38 |
| 4 | 129 | 23 | 38 |

### 5.2 Partição do artigo

`results/artigo/runs/20261122_140634/splits.json`. São três sementes (42, 46 e 47), cinco folds externos e três folds internos. Em cada fold externo o teste tem 38 pacientes e o restante, 152, entra no ciclo interno. A validação interna fica entre 50 e 52 pacientes. A estratificação gravada é `pam50_site`. Esta partição ainda não alimentou nenhuma métrica de classificação.

## 6. Filtro tumoral

O filtro é uma ResNet-18 binária treinada no Breast Cancer Semantic Segmentation (MedOtter/BCSS). Pacientes `TCGA-A2-` e `TCGA-E2-` ficam de fora desse treino, porque são a coorte que o filtro depois pontua. Das 151 ROIs, 34 saíram por esse motivo. Das 148.413 janelas de 224 px (passo 112), 22.624 ficaram no meio do critério e 84.455 foram gravadas: 35.405 de tumor e 49.050 de não-tumor, de 117 pacientes. O split interno do filtro é 81 / 17 / 19 pacientes (56.563 / 9.788 / 18.104 tiles). Tumor exige fração dos códigos 1 e 20 de pelo menos 70%, com pelo menos 80% da janela válida. Não-tumor é essa fração abaixo de 15%.

O checkpoint escolhido é o da época 4. O limiar de Youden, medido na validação do BCSS, ficou em **0,923** (`results/cascata/checkpoints/threshold.json`).

| Conjunto BCSS | n | AUC | Acurácia | Acurácia balanceada | F1 |
|---|---:|---:|---:|---:|---:|
| Validação | 9.788 | 0,982 | 0,937 | 0,933 | 0,921 |
| Teste | 18.104 | 0,982 | 0,944 | 0,934 | 0,925 |

Matriz de teste, na ordem não-tumor / tumor:

|  | Predito não-tumor | Predito tumor |
|---|---:|---:|
| Real não-tumor | 10.827 | 265 |
| Real tumor | 754 | 6.258 |

Na coorte do TCC, dos 382.436 tiles do QC, 41.122 passaram o limiar. Três pacientes ficariam sem tile nenhum. A regra do saco vazio devolve todos os tiles de QC desses pacientes e marca `restored_qc`. O universo oficial, `tumor_f5`, fecha em **43.194 tiles** e os mesmos **190 pacientes** (`results/manifests/tumor/tumor_summary.json`).

Os três pacientes restaurados são `TCGA-E2-A15I` e `TCGA-E2-A1L7` (Normal) e `TCGA-E2-A1LE` (Her2).

O cache de `p_tumor` cobre os 382.436 tiles do QC. A faixa entre um limiar mais baixo e o Youden ainda não tem predição PAM50 (`results/fast_eval/cobertura_limiar.csv`):

| Limiar hipotético | Tiles já no OOF | Tiles na faixa, sem predição PAM50 | Tiles abaixo do limiar novo |
|---:|---:|---:|---:|
| 0,55 | 43.194 | 27.527 | 311.715 |
| 0,65 | 43.194 | 21.580 | 317.662 |

Essa faixa só entra com uma inferência nova dos `best.pt`. O número oficial usa o corte de Youden. O protocolo do artigo trata o filtro como sensibilidade, sem reescolher o limiar, e o universo principal desse desenho é o QC inteiro.

## 7. Modelos que entraram na tabela oficial

Quatro CNNs com pesos ImageNet e um probe de patologia. O treino que gerou os `best.pt` usados na tabela oficial é a receita antiga, gravada nos sidecars de cada fold.

| Modelo | O que treina | Cabeça | Taxa |
|---|---|---|---|
| ResNet-50 | fine-tune, pesos `IMAGENET1K_V2` | Linear, ReLU, Dropout 0,4, Linear 512 para 5 | AdamW, backbone a 10% de 5e-5, cabeça em 5e-5, weight decay 0,03 |
| EfficientNet-B3 | fine-tune, `IMAGENET1K_V1` | a mesma cabeça | a mesma receita |
| DenseNet-161 | fine-tune, `IMAGENET1K_V1` | a mesma cabeça | a mesma receita |
| VGG-19 | fine-tune, `IMAGENET1K_V1` | a mesma cabeça | a mesma receita |
| Phikon | encoder `owkin/phikon` congelado, ViT-B, CLS de 768 | só `Linear(768 → 5)` | 1e-3 na cabeça |

O scheduler desse treino é `CosineAnnealingWarmRestarts` com `T_0 = 10`. O desbalanceamento entra como peso de classe na entropia cruzada, calculado nos pacientes do treino do fold. A augmentação de treino é flip horizontal, flip vertical, rotação de múltiplos de 90° e color jitter leve. Não há recorte aleatório: o tile DeepMED já é o recorte. Validação e teste oficiais usam fundo intacto e normalização ImageNet. AMP em FP16. O Phikon reencoda o tile a cada época, com a mesma augmentação. O cache de embeddings ficou desligado.

A época gravada em `best.pt` é a de maior F1-macro de paciente na validação. Esse valor de validação muda de fold para fold e não é o número do escrito. O número do escrito é o OOF de teste da secção 8.

| Modelo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| ResNet-50 | 0,399 (ép. 15) | 0,432 (ép. 1) | 0,417 (ép. 15) | 0,340 (ép. 7) | 0,398 (ép. 4) |
| EfficientNet-B3 | 0,425 (ép. 28) | 0,347 (ép. 4) | 0,337 (ép. 17) | 0,486 (ép. 3) | 0,405 (ép. 4) |
| DenseNet-161 | 0,412 (ép. 11) | 0,279 (ép. 32) | 0,453 (ép. 7) | 0,504 (ép. 40) | 0,312 (ép. 2) |
| VGG-19 | 0,339 (ép. 16) | 0,270 (ép. 21) | 0,367 (ép. 31) | 0,427 (ép. 3) | 0,250 (ép. 4) |
| Phikon | 0,527 (ép. 31) | 0,382 (ép. 9) | 0,324 (ép. 5) | 0,510 (ép. 28) | 0,439 (ép. 2) |

Vários `best.pt` caem nas primeiras épocas. Continuar o treino até a época 40, no critério de treino, não melhora a validação. A secção 13 mede essa hipótese no teste.

### UNI v1, fora da tabela oficial

O UNI v1 (`MahmoodLab/UNI`, ViT-L/16, CLS de 1024) repetiu o protocolo do Phikon e parou antes dos cinco folds e das 40 épocas.

No fold 0 o treino fechou em 10 épocas. O `best.pt` é a época 5, com F1 de paciente na validação de 0,412. No teste desse fold (38 pacientes, 11.360 tiles): F1 de paciente 0,339, acurácia de paciente 0,553, F1 de tile 0,308, acurácia de tile 0,660. F1 de paciente por classe nesse fold: Basal 0,615, Her2 0,000, LumA 0,714, LumB 0,364, Normal 0,000. A matriz de paciente acerta 4 de 8 Basal, 15 de 19 LumA e 2 de 6 LumB; Her2 (2 pacientes) e Normal (3 pacientes) ficam sem acerto.

No fold 1 o histórico tem 10 épocas, com `best.pt` e `last.pt`. O maior F1 de paciente na validação nesse trecho é 0,243 (épocas 2, 5, 7, 9 e 10 empatam em 0,242). Não há `predicoes_tile_test.csv` nem `train_summary.json`. Os folds 2, 3 e 4 não existem. Sem OOF de cinco folds, o UNI fica fora da tabela oficial.

## 8. Tabela oficial

Fonte: `results/relatorios/TABELA_OFICIAL_PACIENTE.csv`. Voto mole, 190 pacientes, OOF de 5 folds, 43.194 tiles. O baseline «sempre LumA» prevê a classe mais frequente para todo o mundo.

| Modelo | Acurácia | F1-macro | IC 95% | Média ± dp do F1 entre folds |
|---|---:|---:|---|---|
| Sempre LumA | 0,479 | 0,130 | 0,116–0,143 | — |
| ResNet-50 | 0,384 | 0,256 | 0,199–0,312 | 0,246 ± 0,041 |
| EfficientNet-B3 | 0,374 | 0,300 | 0,233–0,358 | 0,282 ± 0,033 |
| DenseNet-161 | 0,468 | 0,258 | 0,212–0,304 | 0,257 ± 0,037 |
| VGG-19 | 0,484 | 0,270 | 0,222–0,318 | 0,263 ± 0,074 |
| Phikon | 0,474 | **0,331** | 0,263–0,400 | 0,327 ± 0,037 |

O Phikon tem o maior F1-macro. A acurácia dele (0,474) fica ao lado da acurácia de prever sempre LumA (0,479). O ganho está nas classes minoritárias, que o baseline zera. O intervalo do Phikon (0,263–0,400) e o da EfficientNet-B3 (0,233–0,358) sobrepõem-se. A VGG-19 tem a maior acurácia (0,484) e o maior desvio entre folds (0,074).

F1 por classe, no mesmo voto mole:

| Modelo | Basal | Her2 | LumA | LumB | Normal |
|---|---:|---:|---:|---:|---:|
| Sempre LumA | 0,000 | 0,000 | 0,648 | 0,000 | 0,000 |
| ResNet-50 | 0,427 | 0,091 | 0,580 | 0,143 | 0,039 |
| EfficientNet-B3 | 0,500 | 0,148 | 0,506 | 0,196 | 0,147 |
| DenseNet-161 | 0,427 | 0,000 | 0,690 | 0,174 | 0,000 |
| VGG-19 | 0,463 | 0,000 | 0,663 | 0,222 | 0,000 |
| Phikon | 0,587 | 0,190 | 0,622 | 0,140 | 0,118 |

DenseNet-161, VGG-19 e o baseline ficam com F1 zero em Her2 e em Normal. A EfficientNet-B3 é a CNN que mais reparte o F1: Basal 0,500, Her2 0,148, Normal 0,147, à custa de LumA (0,506, abaixo das outras redes). O Phikon lidera Basal (0,587) e Her2 (0,190). Nenhuma rede passa de 0,222 em LumB. Normal fica no máximo em 0,147.

O voto majoritário (moda dos tiles, gravado só para comparação) muda pouco o F1-macro: ResNet-50 0,255, EfficientNet-B3 0,313, DenseNet-161 0,258, VGG-19 0,266, Phikon 0,332. Na EfficientNet-B3 o majoritário supera o voto mole (0,313 contra 0,300). A métrica citada como oficial continua a ser o voto mole.

F1-macro de paciente em cada fold de teste, 38 pacientes por fold (`TABELA_POR_FOLD.csv`):

| Modelo | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0,218 | 0,280 | 0,190 | 0,281 | 0,262 |
| EfficientNet-B3 | 0,273 | 0,277 | 0,340 | 0,259 | 0,264 |
| DenseNet-161 | 0,291 | 0,254 | 0,255 | 0,287 | 0,199 |
| VGG-19 | 0,371 | 0,203 | 0,294 | 0,256 | 0,188 |
| Phikon | 0,350 | 0,376 | 0,317 | 0,281 | 0,310 |

O Phikon é o único modelo cujo pior fold de teste ainda fica acima de 0,28. A VGG-19 vai de 0,371 no fold 0 a 0,188 no fold 4.

Dos três pacientes restaurados pelo filtro, as quatro CNNs erram os três. O Phikon acerta um em três. Retirá-los muda o F1-macro oficial em menos de um centésimo: o Phikon passa de 0,331 para 0,325 (`TABELA_RESTORED_QC.csv`).

## 9. Tile e paciente no mesmo OOF

Fonte: `results/figuras/11_agregado/teste_oof_resumo.csv`. O desvio é o desvio entre os cinco folds de teste. Acurácia balanceada é a média dos recalls.

| Modelo | F1 tile | dp | Acurácia tile | Acurácia balanceada tile | F1 paciente | dp | Acurácia paciente | Acurácia balanceada paciente |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0,260 | 0,031 | 0,404 | 0,266 | 0,256 | 0,041 | 0,384 | 0,250 |
| EfficientNet-B3 | 0,254 | 0,029 | 0,387 | 0,267 | 0,300 | 0,033 | 0,374 | 0,307 |
| DenseNet-161 | 0,289 | 0,020 | 0,488 | 0,298 | 0,258 | 0,037 | 0,468 | 0,263 |
| VGG-19 | 0,258 | 0,022 | 0,472 | 0,273 | 0,270 | 0,074 | 0,484 | 0,283 |
| Phikon | 0,309 | 0,018 | 0,488 | 0,315 | 0,331 | 0,037 | 0,474 | 0,329 |

No tile, DenseNet-161 e Phikon empatam na acurácia (0,488) e o Phikon fica à frente no F1 (0,309 contra 0,289). No paciente, a EfficientNet-B3 sobe do quarto F1 de tile (0,254) para o segundo F1 de paciente (0,300). A agregação por paciente não é um espelho do ranking de tile.

Recall de tile no OOF, lido na diagonal das matrizes em `results/figuras/11_agregado/confusion_tile_oof_*.csv`. O suporte é o mesmo para todos os modelos.

| Modelo | Basal (5.286) | Her2 (3.059) | LumA (25.204) | LumB (7.448) | Normal (2.197) |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0,355 | 0,120 | 0,534 | 0,202 | 0,120 |
| EfficientNet-B3 | 0,378 | 0,135 | 0,507 | 0,157 | 0,161 |
| DenseNet-161 | 0,509 | 0,075 | 0,663 | 0,178 | 0,068 |
| VGG-19 | 0,509 | 0,016 | 0,654 | 0,141 | 0,045 |
| Phikon | 0,465 | 0,158 | 0,658 | 0,174 | 0,120 |

A VGG-19 acerta 1,6% dos tiles Her2. A DenseNet-161 acerta 6,8% dos tiles Normal. O Phikon tem o maior recall de tile em Her2 (0,158).

## 10. Matrizes de confusão no paciente

Fonte: `results/figuras/11_agregado/confusion_paciente_oof_*.csv`. Linhas são a classe real, colunas a classe predita pelo voto mole. O suporte é 38, 12, 91, 30 e 19.

### Phikon

| Real \ predito | Basal | Her2 | LumA | LumB | Normal | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Basal | 22 | 2 | 7 | 5 | 2 | 0,579 |
| Her2 | 5 | 2 | 2 | 2 | 1 | 0,167 |
| LumA | 8 | 2 | 60 | 14 | 7 | 0,659 |
| LumB | 2 | 2 | 19 | 4 | 3 | 0,133 |
| Normal | 0 | 1 | 14 | 2 | 2 | 0,105 |
| Precisão | 0,595 | 0,222 | 0,588 | 0,148 | 0,133 | |

O Phikon acerta 22 dos 38 Basal e 2 dos 12 Her2. Dos 19 Normal, 14 caem em LumA. Dos 30 LumB, 19 caem em LumA.

### EfficientNet-B3

| Real \ predito | Basal | Her2 | LumA | LumB | Normal | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Basal | 19 | 4 | 6 | 3 | 6 | 0,500 |
| Her2 | 1 | 2 | 3 | 2 | 4 | 0,167 |
| LumA | 13 | 3 | 40 | 9 | 26 | 0,440 |
| LumB | 3 | 3 | 11 | 5 | 8 | 0,167 |
| Normal | 2 | 3 | 7 | 2 | 5 | 0,263 |
| Precisão | 0,500 | 0,133 | 0,597 | 0,238 | 0,102 | |

É a matriz que menos concentra tudo em LumA: 40 de 91 LumA corretos, e 26 LumA preditos como Normal. Também é a única CNN com algum acerto em Normal (5 de 19) e em Her2 (2 de 12) ao mesmo tempo que a DenseNet e a VGG zeram as duas.

### DenseNet-161

| Real \ predito | Basal | Her2 | LumA | LumB | Normal | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Basal | 16 | 4 | 10 | 3 | 5 | 0,421 |
| Her2 | 5 | 0 | 4 | 1 | 2 | 0,000 |
| LumA | 10 | 2 | 69 | 6 | 4 | 0,758 |
| LumB | 3 | 2 | 16 | 4 | 5 | 0,133 |
| Normal | 3 | 4 | 10 | 2 | 0 | 0,000 |
| Precisão | 0,432 | 0,000 | 0,633 | 0,250 | 0,000 | |

### VGG-19

| Real \ predito | Basal | Her2 | LumA | LumB | Normal | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Basal | 19 | 2 | 15 | 2 | 0 | 0,500 |
| Her2 | 5 | 0 | 5 | 1 | 1 | 0,000 |
| LumA | 12 | 1 | 68 | 5 | 5 | 0,747 |
| LumB | 4 | 3 | 15 | 5 | 3 | 0,167 |
| Normal | 4 | 2 | 11 | 2 | 0 | 0,000 |
| Precisão | 0,432 | 0,000 | 0,596 | 0,333 | 0,000 | |

### ResNet-50

| Real \ predito | Basal | Her2 | LumA | LumB | Normal | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Basal | 16 | 3 | 8 | 6 | 5 | 0,421 |
| Her2 | 4 | 1 | 3 | 2 | 2 | 0,083 |
| LumA | 11 | 0 | 51 | 12 | 17 | 0,560 |
| LumB | 3 | 3 | 13 | 4 | 7 | 0,133 |
| Normal | 3 | 3 | 10 | 2 | 1 | 0,053 |
| Precisão | 0,432 | 0,100 | 0,600 | 0,154 | 0,031 | |

O padrão comum é LumB e Normal escorrerem para LumA, e Her2 se espalhar sem uma coluna estável. Com 12 pacientes Her2, dois acertos já produzem o recall de 0,167 que aparece no Phikon e na EfficientNet-B3.

## 11. Onde as redes concordam

Fonte: `results/relatorios/PARTICAO_FAMILIA.csv`, `CERTAINTY_COUNTS.csv`, `results/relatorios/venn/`. Tudo sobre os 43.194 tiles do OOF. A família ImageNet acerta se qualquer uma das quatro CNNs acerta.

| Região | Tiles | Percentagem |
|---|---:|---:|
| Os dois erram | 12.192 | 28,23% |
| Só a família ImageNet acerta | 9.909 | 22,94% |
| Só o Phikon acerta | 2.108 | 4,88% |
| Os dois acertam | 18.985 | 43,95% |

O Phikon sozinho recupera poucos tiles que todas as CNNs erraram (4,88%). A família ImageNet, pela regra «qualquer uma», cobre mais tiles certos que o Phikon. As quatro CNNs acertam juntas em 9.334 tiles (21,61%). Nenhuma das quatro acerta em 14.300 (33,11%).

Certeza entre as CNNs: 3 ou 4 redes acertam em 15.441 tiles (35,75%); o grupo discordante tem 13.453 (31,15%); nenhuma acerta em 14.300 (33,11%). Desses 15.441 de alta certeza, 12.861 são LumA, 1.772 são Basal, 652 são LumB, e Her2 e Normal têm 78 tiles cada.

Jaccard dos conjuntos de tiles certos. O par mais próximo é DenseNet-161 com VGG-19 (0,618). O Phikon fica entre 0,512 (com a EfficientNet-B3) e 0,583 (com a DenseNet-161).

|  | ResNet-50 | EfficientNet-B3 | DenseNet-161 | VGG-19 | Phikon |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 1,000 | 0,551 | 0,557 | 0,539 | 0,517 |
| EfficientNet-B3 | 0,551 | 1,000 | 0,537 | 0,515 | 0,512 |
| DenseNet-161 | 0,557 | 0,537 | 1,000 | 0,618 | 0,583 |
| VGG-19 | 0,539 | 0,515 | 0,618 | 1,000 | 0,572 |
| Phikon | 0,517 | 0,512 | 0,583 | 0,572 | 1,000 |

Kappa de Cohen sobre o acerto binário de cada tile (`KAPPA_COHEN.csv`). O maior kappa entre redes diferentes é ResNet-50 com EfficientNet-B3 (0,470). O Phikon fica entre 0,341 (EfficientNet-B3) e 0,388 (DenseNet-161). Concordância moderada, compatível com erros que não são os mesmos.

Cosseno médio intra-grupo, todas as classes juntas (`HOMOGENEIDADE_COSSENO.csv`). O grupo «3–4 CNNs certas» é mais coeso que o grupo em que nenhuma CNN acerta, em todas as redes. A diferença é maior no Phikon (0,492 contra 0,404) e na VGG-19 (0,361 contra 0,296).

| Modelo | 3–4 CNNs certas | Discordante | Nenhuma certa |
|---|---:|---:|---:|
| ResNet-50 | 0,573 | 0,547 | 0,534 |
| EfficientNet-B3 | 0,489 | 0,444 | 0,435 |
| DenseNet-161 | 0,522 | 0,499 | 0,489 |
| VGG-19 | 0,361 | 0,301 | 0,296 |
| Phikon | 0,492 | 0,402 | 0,404 |

O Grad-CAM existe para as quatro CNNs, no tile, com alvo igual à classe verdadeira, na última convolução útil. Não há Grad-CAM no Phikon nem na lâmina inteira. As figuras estão em `results/relatorios/gradcam/`. As figuras de método (validação cruzada, CNN contra MIL, fundo, concordância e arquitetura ABMIL) estão em `results/figuras/metodologia/`.

## 12. Teste de fundo

A etapa 08 infere o teste outra vez, com o `best.pt` de cada fold, e troca só o fundo (luminância abaixo de 207). Os modos são ruído gaussiano N(128, 40), desfoque gaussiano de raio 12, e fundo preto. Treino, validação e teste oficial continuam com fundo intacto. A comparação é um McNemar pareado no paciente: `n01` é o caso em que o teste limpo acerta e o fundo alterado erra; `n10` é o contrário. O p é o teste binomial exato. Os 15 testes (5 modelos × 3 fundos) passam por Holm–Bonferroni.

O modo sem fundo é uma inferência nova. No Phikon, na DenseNet-161 e na VGG-19 o F1 coincide com a tabela oficial até a terceira casa. Na EfficientNet-B3 esta passada deu 0,313, e a tabela oficial, lida do CSV de OOF já gravado, é 0,300. A comparação dentro desta secção usa a coluna «sem fundo» do próprio ficheiro.

F1-macro de paciente (`FUNDOS_TESTE_PACIENTE.csv`):

| Modelo | Sem fundo | Gaussiano | Desfoque | Preto |
|---|---:|---:|---:|---:|
| ResNet-50 | 0,253 | 0,244 | 0,236 | 0,175 |
| EfficientNet-B3 | 0,313 | 0,243 | 0,217 | 0,189 |
| DenseNet-161 | 0,263 | 0,220 | 0,251 | 0,098 |
| VGG-19 | 0,270 | 0,245 | 0,239 | 0,143 |
| Phikon | 0,331 | 0,147 | 0,270 | 0,234 |

Quatro comparações ficam abaixo de 0,05 depois do Holm:

| Modelo | Fundo | Limpo certo e fundo errado | Limpo errado e fundo certo | Discordantes | p exato | p de Holm |
|---|---|---:|---:|---:|---:|---:|
| EfficientNet-B3 | gaussiano | 40 | 11 | 51 | 5,7×10⁻⁵ | 6,8×10⁻⁴ |
| DenseNet-161 | preto | 67 | 21 | 88 | 9,2×10⁻⁷ | 1,3×10⁻⁵ |
| VGG-19 | preto | 63 | 18 | 81 | 5,2×10⁻⁷ | 7,8×10⁻⁶ |
| Phikon | gaussiano | 74 | 26 | 100 | 1,7×10⁻⁶ | 2,2×10⁻⁵ |

O Phikon cai de 0,331 para 0,147 quando o fundo vira ruído, com 74 pacientes que o teste limpo acertava e o fundo gaussiano erra. A DenseNet-161 cai de 0,263 para 0,098 com fundo preto. Nas outras onze comparações o Holm fica acima de 0,05. O qui-quadrado com correção é válido em todas: cada par tem pelo menos 30 discordantes.

O desfoque mexe menos que o preto e, no Phikon, menos que o gaussiano (0,270 contra 0,147). O fundo da lâmina entra na decisão. A magnitude depende do par modelo–corrupção.

## 13. Época de maior F1 de treino, no teste

O notebook 15 não retreina. Em cada fold escolhe a época de maior F1-macro de tile no treino, com média móvel de 3 épocas a partir da época 3, e corre o teste com esse `epoch_XXX.pt`. O `best.pt` oficial não é alterado. As predições ficam em `results/eval_treino_best/`. O Phikon não entrou nesta pasta. Nas quatro CNNs a época escolhida é a última disponível no critério: época 40 na ResNet-50, na EfficientNet-B3 e na DenseNet-161, época 30 na VGG-19. O histórico da VGG-19 tem 40 épocas; o F1 de tile no treino cai depois da época 30 (no fold 0, 0,981 na época 30 e 0,963 na época 40).

O F1 de tile no treino, na época escolhida, já está saturado: ResNet-50 entre 0,880 e 0,928, DenseNet-161 entre 0,954 e 0,972, VGG-19 entre 0,962 e 0,981, EfficientNet-B3 entre 0,774 e 0,845. O F1 de paciente no teste não acompanha esse número.

OOF reunido a partir de `predicoes_tile_oof.csv` dessa pasta, voto mole, 190 pacientes e 43.194 tiles. A coluna «oficial» é a tabela da secção 8, para leitura lado a lado.

| Modelo | F1 paciente, época de treino | Acurácia | F1 tile | F1 paciente oficial |
|---|---:|---:|---:|---:|
| ResNet-50 | 0,255 | 0,479 | 0,273 | 0,256 |
| EfficientNet-B3 | 0,278 | 0,437 | 0,263 | 0,300 |
| DenseNet-161 | 0,270 | 0,511 | 0,292 | 0,258 |
| VGG-19 | 0,235 | 0,495 | 0,261 | 0,270 |

F1 por classe nesse voto mole:

| Modelo | Basal | Her2 | LumA | LumB | Normal |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0,450 | 0,000 | 0,667 | 0,160 | 0,000 |
| EfficientNet-B3 | 0,511 | 0,095 | 0,615 | 0,120 | 0,050 |
| DenseNet-161 | 0,494 | 0,000 | 0,688 | 0,095 | 0,074 |
| VGG-19 | 0,388 | 0,000 | 0,690 | 0,095 | 0,000 |

Levar o checkpoint até o pico de treino sobe a acurácia (a DenseNet-161 vai a 0,511, a VGG-19 a 0,495) e empurra ainda mais massa para LumA. O F1-macro de paciente da EfficientNet-B3 cai de 0,300 para 0,278. O da VGG-19 cai de 0,270 para 0,235. O da ResNet-50 fica em 0,255. A DenseNet-161 sobe de 0,258 para 0,270 e continua abaixo do Phikon oficial (0,331). O voto majoritário nessa mesma inferência dá ResNet-50 0,250, EfficientNet-B3 0,261, DenseNet-161 0,275 e VGG-19 0,237.

F1-macro de paciente no teste de cada fold, com a época de treino (`selecao.json`):

| Modelo | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0,309 | 0,344 | 0,219 | 0,258 | 0,220 |
| EfficientNet-B3 | 0,259 | 0,274 | 0,271 | 0,310 | 0,211 |
| DenseNet-161 | 0,339 | 0,205 | 0,281 | 0,297 | 0,225 |
| VGG-19 | 0,295 | 0,338 | 0,203 | 0,314 | 0,267 |

A escolha pelo F1 de validação do paciente, que é a do `best.pt` oficial, continua a ser a que sustenta o melhor F1 de teste entre estas duas regras, no conjunto das quatro redes. O pico de treino documenta sobreajuste: F1 de tile no treino acima de 0,90 com F1 de paciente no teste entre 0,21 e 0,34.

## 14. Reagregação dos OOF oficiais, sem retreino

`results/fast_eval/resumo.csv` releu os 43.194 tiles e os 190 pacientes já preditos. O voto mole do Phikon reproduz 0,331. A UNI não entra: faltam cinco folds. Nenhuma reagregação de um modelo sozinho supera o voto mole do Phikon.

Variantes, F1-macro de paciente:

| Modelo | Voto mole | Top 25% menor entropia | Top 30% menor entropia | Peso `p_tumor` | Top 30% com peso `p_tumor` | O mesmo, calibrado entre folds |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0,256 | 0,251 | 0,262 | 0,264 | 0,257 | 0,230 |
| EfficientNet-B3 | 0,300 | 0,277 | 0,287 | 0,312 | 0,289 | 0,289 |
| DenseNet-161 | 0,258 | 0,279 | 0,257 | 0,257 | 0,265 | 0,249 |
| VGG-19 | 0,270 | 0,277 | 0,268 | 0,267 | 0,281 | 0,266 |
| Phikon | 0,331 | 0,300 | 0,305 | 0,320 | 0,314 | 0,310 |

O maior ganho de um modelo isolado é a EfficientNet-B3 com peso `p_tumor`: 0,312, ainda abaixo do Phikon. Cortar os tiles mais incertos piora o Phikon (0,331 para 0,300 no top 25%). A calibração de temperatura e de prior entre folds também piora o Phikon (0,310) e a ResNet-50 (0,230).

A fusão tardia do Phikon com a EfficientNet-B3, média das probabilidades já agregadas por paciente:

| Fusão | Acurácia | F1-macro | Basal | Her2 | LumA | LumB | Normal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pesos iguais, voto mole | 0,453 | 0,325 | 0,605 | 0,182 | 0,601 | 0,151 | 0,087 |
| Pesos pelo F1 de validação, voto mole | 0,463 | 0,329 | 0,605 | 0,182 | 0,616 | 0,148 | 0,093 |
| Pesos iguais, top 30% com `p_tumor` | 0,437 | 0,334 | 0,571 | 0,190 | 0,568 | 0,179 | 0,160 |
| Pesos pela validação, top 30% com `p_tumor` | 0,437 | 0,328 | 0,571 | 0,190 | 0,570 | 0,179 | 0,128 |

O melhor valor desta bateria é **0,334**, três milésimos acima do Phikon sozinho (0,331), com acurácia menor (0,437 contra 0,474). A tabela oficial não foi reescrita com esse número. A fusão usa tiles que já passaram pelo Youden. Os 27.527 tiles entre 0,55 e 0,923 continuam sem predição PAM50. Não há pasta `results/fast_eval/rescore/`.

## 15. MIL, no apêndice

O multiple instance learning classifica o paciente direto, com um saco de embeddings do Phikon congelado e atenção com porta (Ilse et al.). O encoder não treina. Há no máximo 512 tiles por saco na avaliação, reamostrados no treino. Early stopping com paciência 10 sobre o F1 de paciente na validação. Dois universos: A é o pós-filtro (43.194 tiles) e B é o QC inteiro (382.436). Fonte: `MIL_UNIVERSO_A_vs_B.csv` e `MIL_PACIENTE.csv`.

| Universo | Tiles | Acurácia | F1-macro | IC 95% | Basal | Her2 | LumA | LumB | Normal |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A, pós-filtro | 43.194 | 0,305 | 0,246 | 0,190–0,303 | 0,354 | 0,150 | 0,462 | 0,073 | 0,190 |
| B, só QC | 382.436 | 0,258 | 0,241 | 0,186–0,296 | 0,500 | 0,063 | 0,162 | 0,311 | 0,169 |

Os dois ficam abaixo do Phikon da tabela oficial (0,331). Tirar o filtro sobe LumB (0,073 para 0,311) e Basal (0,354 para 0,500) e derruba LumA (0,462 para 0,162). O F1-macro quase não muda. O hold-out de 38 pacientes deu o mesmo F1 nos dois universos, 0,280 (IC 0,153–0,386), com Her2 e Normal em zero.

A ablação do desbalanceamento está noutro ficheiro e não coincide com a linha do apêndice. As duas ficam reproduzidas como foram gravadas (`MIL_ABLACAO_DESBALANCEAMENTO.csv`).

Universo pós-filtro:

| Variante | Acurácia | F1-macro | IC 95% | Her2 | Normal |
|---|---:|---:|---|---:|---:|
| Pesos e oversampling | 0,389 | 0,300 | 0,236–0,363 | 0,227 | 0,133 |
| Só pesos | 0,505 | 0,258 | 0,207–0,315 | 0,000 | 0,091 |
| Só oversampling | 0,347 | 0,256 | 0,191–0,321 | 0,207 | 0,100 |
| Sem correção | 0,526 | 0,223 | 0,187–0,258 | 0,000 | 0,000 |

Universo só QC:

| Variante | Acurácia | F1-macro | IC 95% | Basal | Her2 | LumA | LumB | Normal |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Pesos e oversampling | 0,247 | 0,237 | 0,179–0,294 | 0,339 | 0,122 | 0,286 | 0,219 | 0,219 |
| Só pesos | 0,589 | 0,336 | 0,289–0,382 | 0,681 | 0,000 | 0,705 | 0,292 | 0,000 |
| Só oversampling | 0,311 | 0,248 | 0,197–0,307 | 0,371 | 0,053 | 0,469 | 0,176 | 0,169 |
| Sem correção | 0,611 | 0,328 | 0,276–0,380 | 0,632 | 0,000 | 0,737 | 0,270 | 0,000 |

No QC, «só pesos» chega a F1 0,336 com acurácia 0,589, e Her2 e Normal em zero. O F1 sobe porque Basal, LumA e LumB sobem, enquanto duas classes continuam sem nenhum acerto. A linha que o apêndice cita como resultado do MIL é a da primeira tabela desta secção (0,246 e 0,241), não a da ablação.

O YAML atual do MIL pede no máximo 192 tiles por paciente no treino e dropout 0,5 na atenção. Os números desta secção são os do treino já gravado, anterior a essa alteração.

## 16. Hardware dos treinos oficiais

Fonte: `results/relatorios/hardware_04_cnn.md` e `hardware_05_phikon.md`. Amostragem de 5 em 5 segundos, na GTX 1080, durante as etapas 04 e 05. A energia da GPU é a integral de `power.draw`. A energia da CPU ficou por preencher: o LibreHardwareMonitor não estava ativo, e a temperatura de encapsulamento da CPU não foi lida.

| Etapa | Duração | Amostras | Utilização GPU | VRAM média | Potência média | Temperatura média | Energia GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 04, quatro CNNs | 383 min | 65.118 | 94,2% (p95 99%) | 2,85 GB | 169 W | 62 °C | 1.078 Wh |
| 05, Phikon | 210 min | 12.327 | 95,6% (p95 99%) | 1,46 GB | 197 W | 71 °C | 689 Wh |

A utilização de CPU ficou em cerca de 8% nos dois treinos, com o relógio lido cravado em 4.400 MHz. O limite de potência por software da GPU apareceu em 3.649 amostras das CNNs e em 3.961 do Phikon. Não houve thermal throttle (`sw_thermal` e `hw_slowdown` em zero amostras). A VRAM das CNNs chegou a 6,4 GB no pico, com média de 2,9 GB. O Phikon usou no máximo 2,0 GB. Os dois treinos juntos consumiram cerca de 1,77 kWh na GPU.

Não há `hardware_051_uni.md`. O treino parcial do UNI não gerou o relatório agregado da etapa 13.

## 17. Receita nova, ainda sem retreino

`configs/default.yaml` e `ALTERACOES_F1_PACIENTE.md` descrevem a receita posterior. Ela muda o treino e a agregação, e ainda não produziu um OOF próprio.

| Peça | Receita que gerou a tabela oficial | Receita atual do YAML |
|---|---|---|
| Loss | entropia cruzada com peso de classe | `logit_adjust`, `tau` 1,0; peso de classe desligado |
| Sampler | shuffle | `WeightedRandomSampler` por paciente e classe |
| Scheduler | `CosineAnnealingWarmRestarts`, `T_0 = 10` | cosseno com 2 épocas de aquecimento |
| Checkpoint | época de maior `val_f1_patient` | média móvel de 3 épocas e soup dos 3 melhores |
| Cabeça do probe | `Linear(768 → 5)` no CLS | `cls_mean`: LayerNorm, dropout 0,4, linear sobre CLS concatenado à média dos patches |
| Fundo no treino | intacto | gaussiano ou desfoque com probabilidade 0,20 |
| Agregação oficial pedida | voto mole | `topk_ptumor`, 30% de menor entropia, peso `p_tumor`, calibração `fold_val` |
| Limiar tumoral | Youden 0,923 | `threshold_override: null` (mantém o Youden) |

A etapa 06, se for reexecutada com o YAML atual, grava o método do YAML como linha oficial e deixa o voto mole ao lado. Os CSV oficiais já gravados continuam no voto mole. Um `last.pt` da receita antiga é recusado: o retreino pede `force=True`. O notebook 14 é o caminho previsto para esse retreino. A tentativa registada no próprio notebook parou no Phikon, antes de qualquer época nova.

## 18. Protocolo do artigo, ainda sem métrica

`configs/artigo.yaml` trava a pergunta: em PAM50 a partir de tiles H&E de TCGA-BRCA, um extrator fundacional congelado (Phikon ou UNI v1) com ABMIL supera agregadores mais simples e uma CNN ajustada de ponta a ponta, sob o mesmo protocolo. O universo principal é o QC de 382.436 tiles, sem filtro tumoral. A métrica primária continua a ser o F1-macro de paciente. A seleção de hiperparâmetro e de época usa só a perda de validação interna. O bootstrap passa a 10.000 reamostras. Há teste de permutação com 1.000 repetições, fora a CNN. Os contrastes primários comparam ABMIL com regressão logística, ABMIL com MLP, Phikon com UNI e cada ABMIL com a ResNet-50 em fine-tune.

Os modelos primários são `phikon_logreg`, `phikon_mlp`, `phikon_abmil`, `uni_logreg`, `uni_mlp`, `uni_abmil`, `resnet50_finetune` e `resnet50_frozen_head`. O Phikon-v2 fica de fora: o pré-treino inclui TCGA e as fontes da licença não coincidem.

A corrida `results/artigo/runs/20261122_140634/` gravou:

- `env.json`: Python 3.12.9, RTX 4050 Laptop, PyTorch 2.6.0+cu124;
- `qc_summary.json` e `manifest.parquet`, com os 190 pacientes e os 382.436 tiles;
- `splits.json` das três sementes;
- `checklist.json` e `limitacoes.json`;
- `protocol_hash.txt`: `ca4eaeafc997b89316cd290faa6e1c66955526893e5cf7bbd6d67da38d3a281c`;
- `resnet50.log`, interrompido no primeiro fold da semente 42.

Não existem `metricas.csv`, `tabela_artigo.csv`, `robustez.csv`, `permutacao.csv`, `sensibilidade.csv` nem `por_sitio.csv`. Não há cache de embeddings do Phikon nem do UNI em `results/artigo/`. O notebook 16 recusa extração, agregadores, permutação, atenção e sensibilidade; o comando `python scripts/run_artigo.py` é o que percorre o protocolo inteiro.

Itens do checklist que o código já cobre: desfecho e métrica definidos antes do resultado, seleção só na validação interna, paciente exclusivo de um teste, normalização só no treino do fold, universo principal sem filtro tumoral, sensibilidade do filtro sem reescolher limiar, bootstrap e Holm, permutação, e a instabilidade de Her2 e Normal escrita no relatório. Continuam pendentes a revisão cega do mapa de atenção por patologista, a validação externa, a leitura integral da licença gated do UNI e do PDF da Owkin, e o DOI do código.

Limitações já registadas em `limitacoes.json`: 190 pacientes, com Her2 em 12 e Normal em 19; ausência de coorte externa; o Phikon foi pré-treinado em tiles do TCGA; o mapa de atenção é ilustração até haver revisão cega; o UNI v1 é CC-BY-NC-ND 4.0 e os pesos não podem ser redistribuídos; empate ou derrota do ABMIL perante o probe linear é um resultado publicável neste desenho.

## 19. O que estes números permitem dizer

O protocolo oficial do TCC, com voto mole e OOF de cinco folds, coloca o probe Phikon à frente das quatro CNNs ImageNet no F1-macro de paciente: 0,331, com intervalo 0,263–0,400. A segunda posição é a EfficientNet-B3, com 0,300 (0,233–0,358). Os intervalos sobrepõem-se. Com 190 pacientes e classes de 12 e 19 casos, a diferença de três centésimos entre o primeiro e o segundo não separa os dois de forma estável.

A acurácia não conta a mesma história. Prever sempre LumA já acerta 0,479 dos pacientes e tem F1-macro 0,130, porque zera as outras quatro classes. VGG-19 (acurácia 0,484, F1 0,270) e Phikon (acurácia 0,474, F1 0,331) acertam uma fração parecida de pacientes. O Phikon acerta mais Basal e é o único, junto com a EfficientNet-B3 e a ResNet-50, com F1 acima de zero nas cinco classes.

Her2 e Normal continuam frágeis em todos os modelos oficiais. O melhor F1 de Her2 é 0,190 (Phikon, 2 acertos em 12). O melhor F1 de Normal é 0,147 (EfficientNet-B3, 5 acertos em 19). LumB não passa de 0,222 (VGG-19). A maior parte dos erros de LumB e de Normal vai para LumA.

Reagrupar os tiles já pontuados não muda o ranking. A melhor fusão Phikon + EfficientNet-B3 chega a 0,334. Escolher a época de maior F1 de treino, em vez da época de melhor validação, não ultrapassa o Phikon e piora EfficientNet-B3 e VGG-19. O MIL do apêndice fica em 0,246 no universo filtrado. O teste de fundo mostra dependência do fundo da lâmina em quatro pares modelo–corrupção, com o Phikon especialmente sensível ao ruído gaussiano.

O UNI não tem os cinco folds: o fold 0 fechou em 10 épocas e o fold 1 parou sem teste. A receita nova do YAML ainda não tem um OOF próprio. O protocolo do artigo tem manifesto, hashes e splits, e ainda não tem métrica de classificação. Os 21.580 a 27.527 tiles entre 0,55 ou 0,65 e o Youden também ainda não têm predição de subtipo.

## 20. Onde está cada número

| Conteúdo | Ficheiro |
|---|---|
| QC | `results/manifests/qc/qc_summary.json` |
| Distribuição do dataset | `results/manifests/tiles_manifest.csv`, `tiles_manifest_qc.csv`, `tiles_manifest_tumor.csv`, `qc/qc_by_label.csv`, `qc/qc_by_site.csv`, `qc/qc_by_slide.csv`, `folds_by_label.csv`, `split_holdout.csv` |
| Folds do TCC | `results/manifests/split_summary.json` |
| Filtro e limiar | `results/cascata/checkpoints/threshold.json`, `results/manifests/tumor/tumor_summary.json` |
| Tabela oficial | `results/relatorios/TABELA_OFICIAL_PACIENTE.csv` |
| F1 por fold de teste | `results/relatorios/TABELA_POR_FOLD.csv` |
| Pacientes restaurados | `results/relatorios/TABELA_RESTORED_QC.csv` |
| Tile e paciente, com desvio | `results/figuras/11_agregado/teste_oof_resumo.csv` |
| Matrizes OOF | `results/figuras/11_agregado/confusion_*_oof_*.csv` |
| Concordância | `results/relatorios/PARTICAO_FAMILIA.csv`, `CERTAINTY_COUNTS.csv`, `results/relatorios/venn/` |
| Fundos e McNemar | `results/relatorios/FUNDOS_TESTE_PACIENTE.csv`, `FUNDOS_MCNEMAR_PACIENTE.csv` |
| MIL | `results/relatorios/MIL_PACIENTE.csv`, `MIL_UNIVERSO_A_vs_B.csv`, `MIL_ABLACAO_DESBALANCEAMENTO.csv` |
| Reagregação | `results/fast_eval/resumo.csv`, `por_classe.csv`, `cobertura_limiar.csv` |
| Época de melhor treino | `results/eval_treino_best/<modelo>/fold*/selecao.json` e `predicoes_tile_oof.csv` |
| UNI, fold 0 | `results/checkpoints/uni/fold0/metrics_test_resumo.csv`, `metrics_per_class.csv` |
| UNI, fold 1 incompleto | `results/checkpoints/uni/fold1/history.json` |
| Hardware | `results/relatorios/hardware_04_cnn.md`, `hardware_05_phikon.md` |
| Laudo | `results/relatorios/LAUDO_PIPELINE.pdf`, `LAUDO_PIPELINE.html` |
| Figuras de método | `results/figuras/metodologia/` |
| Receita nova ainda sem OOF | `ALTERACOES_F1_PACIENTE.md`, `configs/default.yaml`, `notebooks/14_f1_paciente.ipynb` |
| Protocolo do artigo | `configs/artigo.yaml`, `results/artigo/runs/20261122_140634/` |
| Descrição do pipeline do TCC | `NOTEBOOKS_E_LIBS.md` |
