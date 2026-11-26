"""Project-specific texts for tools/build_notebook.py."""
ACCELERATOR = "nvidiaTeslaT4"
PROBES = ["eicu_crd.patient", "eicu_crd.vitalperiodic"]

INTRO = """# 🏥 Federated ICU Mortality on eICU-CRD (Kaggle)

**Every hospital is a client.** The same MLP is trained centrally, locally inside each hospital, with **FedAvg**,
with **FedProx** and as **personalised FedAvg**, then tested on held-out patients *and* on hospitals never seen in training.

**Before Run All**
1. Accelerator **GPU T4** · Internet **On**.
2. Add-ons → **Google Cloud Services** → attach the Google account that has PhysioNet BigQuery access → tick
   **BigQuery** and **Cloud Storage**.
3. Set `project_id` in the Config cell (your GCP project with billing).

**Resume:** the cohort query result, every model checkpoint and the reports are kept in a private bucket
(`gs://<project_id>-mimic-ckpt/eicu-federated-mortality/`). If the session stops, just **Run All** again: BigQuery is
skipped and training continues where it stopped (mid-epoch / mid-federation).

Pipeline (~20–40 min on T4): BigQuery (full eICU, ~1 min) → features + federated split → APACHE IVa & LogReg baselines →
centralised MLP → local-only → FedAvg → FedProx → personalised FedAvg → evaluation → report."""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

cfg = Config(
    project_id="mimic-cxr-training",   # <-- your GCP project ID (billing + BigQuery); bucket is created automatically
    work_dir="/kaggle/working/eicu_fl",
    rounds=200, client_frac=0.3, local_epochs=1,   # federated settings
    fedprox_mu=0.01,
    unseen_hospital_frac=0.2,                      # hospitals held out completely
    run_name="main",                               # change to start a fresh set of checkpoints
)
cfg"""
