# Results — Federated ICU mortality prediction on eICU-CRD

**Task:** in-hospital death from the first 24 h of the first ICU stay (stays ≥ 24 h,
age ≥ 16). **Data:** full eICU-CRD via BigQuery — 101,635 patients, mortality 9.1%.

**Federated setup:** every hospital with ≥ 100 patients is a client
(126 clients). 32 hospitals (20%) are held out
completely to test generalisation to new hospitals; 49 smaller hospitals are not used.
Inside client hospitals, patients are split 70/15/15 (train/val/test).
All neural settings use the same MLP (128, 64). FedAvg/FedProx: 200 rounds max,
30% of clients per round, 1 local epoch(s), FedProx μ = 0.01.

## Data
| part | hospitals | patients | deaths | mortality |
|---|---|---|---|---|
| train | 126 | 57,406 | 5,216 | 0.091 |
| val | 126 | 12,302 | 1,144 | 0.093 |
| test | 126 | 12,302 | 1,099 | 0.089 |
| unseen | 32 | 19,625 | 1,796 | 0.092 |

![non-IID](figures/non_iid.png)

## Results
| method | eval_set | n | deaths | auroc | auroc_95ci | auprc | brier | ece |
|---|---|---|---|---|---|---|---|---|
| APACHE IVa | internal test (training hospitals) | 10,237 | 956 | 0.834 | 0.821–0.845 | 0.401 | 0.072 | 0.037 |
| APACHE IVa | unseen hospitals | 16,842 | 1,568 | 0.835 | 0.826–0.845 | 0.380 | 0.072 | 0.030 |
| LogReg (centralised) | internal test (training hospitals) | 12,302 | 1,099 | 0.858 | 0.848–0.870 | 0.432 | 0.064 | 0.011 |
| LogReg (centralised) | unseen hospitals | 19,625 | 1,796 | 0.864 | 0.855–0.873 | 0.435 | 0.065 | 0.007 |
| Centralised MLP | internal test (training hospitals) | 12,302 | 1,099 | 0.867 | 0.856–0.878 | 0.453 | 0.063 | 0.013 |
| Centralised MLP | unseen hospitals | 19,625 | 1,796 | 0.873 | 0.864–0.880 | 0.459 | 0.064 | 0.012 |
| Local only | internal test (training hospitals) | 12,302 | 1,099 | 0.786 | 0.772–0.799 | 0.291 | 0.074 | 0.024 |
| Local only | unseen hospitals | 19,625 | 1,796 | 0.810 | 0.798–0.820 | 0.348 | 0.075 | 0.063 |
| FedAvg | internal test (training hospitals) | 12,302 | 1,099 | 0.838 | 0.826–0.851 | 0.406 | 0.065 | 0.005 |
| FedAvg | unseen hospitals | 19,625 | 1,796 | 0.845 | 0.835–0.854 | 0.406 | 0.067 | 0.011 |
| FedProx | internal test (training hospitals) | 12,302 | 1,099 | 0.847 | 0.835–0.859 | 0.426 | 0.064 | 0.008 |
| FedProx | unseen hospitals | 19,625 | 1,796 | 0.856 | 0.846–0.864 | 0.427 | 0.066 | 0.010 |
| FedAvg + local fine-tune | internal test (training hospitals) | 12,302 | 1,099 | 0.849 | 0.839–0.861 | 0.425 | 0.064 | 0.006 |

Internal test: ![ROC/PR internal](figures/roc_pr_internal.png)

Unseen hospitals: ![ROC/PR unseen](figures/roc_pr_unseen.png)

![calibration internal](figures/calibration_internal.png) ![calibration unseen](figures/calibration_unseen.png)

## Inside each hospital
AUROC computed separately in every client hospital whose test part has ≥ 5 deaths and
≥ 5 survivors (no per-hospital counts are published). `beats_local_only` = share of these
hospitals where the method is better than the hospital's own local model.

| method | hospitals | median_auroc | q25 | q75 | worst_auroc | beats_local_only |
|---|---|---|---|---|---|---|
| APACHE IVa | 3 | 0.814 | 0.786 | 0.838 | 0.758 | 1.000 |
| Centralised MLP | 70 | 0.876 | 0.825 | 0.910 | 0.646 | 0.900 |
| FedAvg | 70 | 0.843 | 0.796 | 0.873 | 0.594 | 0.814 |
| FedAvg + local fine-tune | 70 | 0.846 | 0.796 | 0.872 | 0.573 | 0.857 |
| FedProx | 70 | 0.848 | 0.800 | 0.881 | 0.599 | 0.829 |
| Local only | 70 | 0.783 | 0.715 | 0.846 | 0.540 | – |
| LogReg (centralised) | 70 | 0.862 | 0.808 | 0.891 | 0.569 | 0.829 |

![per hospital](figures/per_hospital_auroc.png)

## Federated training
Best round: FedAvg 25, FedProx 55 · centralised best epoch 7.

![convergence](figures/fl_convergence.png)

---
Simulation on one machine (no real network). Normalisation statistics come from client training rows only — in a
real deployment they would be aggregated as sums from each hospital. Local-only on unseen hospitals = average of all
local models. Runtime 3.1 min. Aggregate results only; no patient-level data or model weights in this repo.
