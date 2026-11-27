# Federated ICU Mortality on eICU-CRD 🏥🔗

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Does federated learning help hospitals predict ICU mortality without pooling their data? This repo treats every hospital
in **eICU-CRD** as a separate client. It trains the same MLP five ways on the **full dataset** and compares them inside
each hospital and on hospitals the models never saw.

| Setting | What it means |
|---|---|
| **Centralised** | All training data pooled (upper bound, not possible in practice) |
| **Local only** | Each hospital trains alone on its own patients |
| **FedAvg** | Hospitals train locally and the server averages their weights (McMahan et al., 2017) |
| **FedProx** | FedAvg plus a proximal term for non-IID clients (Li et al., 2020) |
| **FedAvg + local fine-tune** | The federated model personalised for each hospital |
| Baselines | **APACHE IVa** predicted mortality (shipped with eICU), centralised logistic regression |

**Why eICU:** 200+ US hospitals with very different sizes, case mix and mortality give a *real* non-IID federated
setup, where most federated papers only simulate one by splitting a single hospital's data.

## Task and cohort
- **Label:** in-hospital death (`hospitaldischargestatus = 'Expired'`).
- **Cohort:** the first ICU stay per patient, age ≥ 16, ICU stay ≥ 24 h.
- **Features (first 24 h only):** APACHE IV day-1 physiology (`apacheapsvar`), comorbidities (`apachepredvar`,
  outcome columns excluded), vital-sign and lab aggregates, unit type, admission source and admission diagnosis.
- **Split:** hospitals with ≥ 100 patients are clients. 20% of them are **held out completely** (external test). Patients
  in the remaining hospitals are split 70/15/15 by patient.
- **Evaluation:** AUROC (bootstrap 95% CI), AUPRC, Brier score and ECE on the internal test and on unseen hospitals,
  plus the AUROC **inside each hospital** and how often each method beats the hospital's own local model.

## Run on Kaggle (~20–40 min on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set Accelerator **GPU T4** and Internet **On**.
2. Add-ons → **Google Cloud Services**: attach the Google account that has PhysioNet BigQuery access and tick
   **BigQuery** + **Cloud Storage**.
3. Set `project_id` in the Config cell, then **Run All**.

The notebook is split into one cell per step (cohort → features → baselines → centralised → local → FedAvg → FedProx →
personalised → evaluate → report). At the end, download `results_for_github.zip` and unzip it here as `results/`.

### Fast and resumable
- **BigQuery runs once.** `EXPORT DATA` writes the cohort as Parquet straight into a private, auto-created bucket
  (`gs://<project_id>-mimic-ckpt/eicu-federated-mortality/`). Later runs download it and skip BigQuery.
- **Training continues where it stopped.** The centralised model saves model, optimizer, RNG and *position inside the
  epoch* every few minutes. FedAvg/FedProx save the global model and round, and local-only training saves each finished
  hospital. Run All again in a new session to continue. Client sampling and batch order depend only on
  (seed, round, client), so a resumed run gives the same result as an uninterrupted one (tested).

## Outputs
- `results/REPORT.md`: tables and figures (ROC/PR, calibration, per-hospital AUROC, convergence, non-IID view).
- Model weights (`central_mlp.pth`, `fedavg.pth`, `fedprox.pth`, `local_models.pth`, `fedavg_finetuned.pth`) are
  written to `/kaggle/working/eicu_fl/model/` and to your bucket. **They are not published here** (see below).

## Local tests / CI
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
python -m pytest -q            # synthetic eICU-shaped tables in DuckDB: real SQL, all FL settings, resume, report
python tools/build_notebook.py # regenerate the Kaggle notebook after editing src/
```

## Data, privacy and licence
- **eICU-CRD v2.0:** Pollard T. et al., *Scientific Data* 5, 180178 (2018). This is credentialed PhysioNet data: you need
  your own PhysioNet credentialing, the CITI course and a signed DUA for eICU-CRD.
- This repository contains **code and aggregate metrics only**: no data, no patient-level outputs and no model weights,
  because weights trained on credentialed data can leak training records. Rows describing fewer than 10 patients are
  removed from all published tables. No data is sent to any online LLM API.
- Code: MIT licence.

**Limitation:** this is a simulation of federated training on one machine (no network, no secure aggregation). The
results show what is achievable statistically, not a deployment.
