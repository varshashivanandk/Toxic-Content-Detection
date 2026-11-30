# Toxic Content Detection - HateBERT + BiLSTM Multi-Task Framework

Code and results for the paper **"A Domain-Adaptive Multi-Task Learning Framework for Explainable Toxicity Detection in Social Media"** (RV University).

The model combines a HateBERT encoder, a 2-layer BiLSTM and attention pooling with two task heads: 6-label explicit toxicity (Jigsaw) and binary implicit hate (IHC). It uses SBIC and an OLID training split as extra supervision, and LIME for post-hoc explanations.

## Repository structure

```
code/
  HateBERT_Ablation_Journal_v9_FIXED_CHECKPOINT.ipynb   main pipeline (training, evaluation, cross-dataset, LIME error analysis, multi-seed runs)
  journal_additions_kaggle.ipynb                        significance suite vs. all baselines + cluster summary tables
  archive/HateBERT_BiLSTM_initial.ipynb                 earlier version (does not produce the paper's results)
Data/                                                   raw datasets: jigsaw, implicit_hate (IHC), SBIC, hatexplain, olid
results/
  metrics/    JSON / LaTeX result files
  figures/    all plots (LIME examples in figures/lime/)
  logs/       console output of the runs that produced the paper's numbers
```

## Where each paper table comes from

| Paper | Source file |
|---|---|
| Table III — comparison with baselines (mean of 3 seeds) | `results/metrics/seed_results_raw.json`, `results/metrics/ieee_results.tex`, `results/logs/multiseed_log.txt` |
| Table IV — significance tests | `results/logs/significance_suite_output.txt` (from `code/journal_additions_kaggle.ipynb`) |
| Table V — cross-dataset evaluation | `results/metrics/generalisation_results.json`, `results/logs/main_pipeline_log.txt` |
| Table VI — error clusters | `results/metrics/error_analysis.json`, `results/logs/cluster_summary_output.txt` |
| Fig. 3 — baseline comparison | `results/figures/ieee_results_table.png`, `results/figures/seed_variance_boxplot.png` |
| Fig. 4 — LIME explanation | `results/figures/lime/` |

## Main results

**Explicit (6-label) and implicit hate detection — mean ± std over seeds 42, 123, 2024**

| Model | Explicit Macro-F1 | Explicit ROC-AUC | Implicit F1 | Implicit ROC-AUC |
|---|---|---|---|---|
| DistilBERT-only | 0.845 ± 0.001 | 0.989 ± 0.000 | 0.979 ± 0.002 | 0.995 ± 0.000 |
| HateBERT-only | 0.868 ± 0.001 | 0.991 ± 0.000 | 0.981 ± 0.001 | 0.997 ± 0.000 |
| DistilBERT+LSTM | 0.839 ± 0.002 | 0.988 ± 0.000 | 0.979 ± 0.001 | 0.996 ± 0.000 |
| DistilBERT+BiLSTM | 0.842 ± 0.001 | 0.989 ± 0.000 | 0.980 ± 0.001 | 0.996 ± 0.000 |
| HateBERT+LSTM | 0.855 ± 0.001 | 0.990 ± 0.000 | 0.980 ± 0.001 | 0.996 ± 0.000 |
| **HateBERT+BiLSTM (proposed)** | **0.873 ± 0.000** | **0.992 ± 0.000** | **0.981 ± 0.002** | **0.997 ± 0.000** |

**Cross-dataset, binary toxic / non-toxic F1 (single seed)**

| Model | Jigsaw-test | HateXplain | OLID (held-out 20%) |
|---|---|---|---|
| DistilBERT-only | 0.921 | 0.730 | 0.659 |
| HateBERT-only | 0.926 | 0.751 | 0.668 |
| DistilBERT+LSTM | 0.922 | 0.728 | 0.659 |
| DistilBERT+BiLSTM | 0.923 | 0.730 | 0.659 |
| HateBERT+LSTM | 0.920 | 0.752 | 0.681 |
| **HateBERT+BiLSTM (proposed)** | **0.938** | **0.766** | 0.668 |

## How to run

1. Open `code/HateBERT_Ablation_Journal_v9_FIXED_CHECKPOINT.ipynb` on a GPU machine (the runs above used an NVIDIA A100 20 GB MIG instance, CUDA 11.7, `transformers==4.40.2`).
2. Set the data and output paths in the config cell. The notebook expects preprocessed CSVs (`jigsaw_balanced.csv`, `implicit_hate_preprocessed.csv`, `SBIC_preprocessed.csv`, `hatexplain_preprocessed.csv`, `olid_preprocessed.csv`), derived from the raw files in `Data/`.
3. Run the cells in order. The multi-seed runner trains all 6 models × 3 seeds (about 5 h on the hardware above).
4. Then run `code/journal_additions_kaggle.ipynb` for the significance suite and cluster tables. It reads `seed_results_raw.json` and `generalisation_results.json`.

## Implementation notes

These describe what the code does, for anyone reproducing or extending the results:

- **Jigsaw balancing:** `balance_jigsaw_df` undersamples all-clean rows to 4× the number of toxic rows and duplicates rare-label rows (threat ×6, severe_toxic ×3, identity_hate ×3). This happens before the train/validation/test split.
- **IHC negatives:** the 6,345 implicit-hate posts are paired with an equal number of clean Jigsaw comments as the non-hate class.
- **Encoder:** the proposed model and HateBERT+LSTM use a HateBERT checkpoint with extra masked-language-model training on OLID (`hatebert_olid_adapted`). The HateBERT-only baseline uses `GroNLP/hateBERT`.
- **Cross-dataset table:** the five baselines are trained as binary classifiers on Jigsaw for this experiment. The proposed model is the full multi-task model.
- **Significance tests:** bootstrap over the three per-seed scores of each model, 10,000 resamples.
- **Error clusters:** KMeans (k = 6) on LIME word weights plus prediction confidence and error type. The cluster names are assigned in a fixed order in the code.

## Authors

Varsha Shivanand K, Veena Shanmukh Bagildavar, Yashwitha T S, Venessa Chrisy S, Madderla Chiranjeevi — School of Computer Science and Engineering, RV University, Bengaluru.
