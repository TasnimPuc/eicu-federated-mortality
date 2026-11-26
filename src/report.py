from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .metrics import md


def build(out: Path, res: pd.DataFrame, ph_sum: pd.DataFrame, s: dict) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    for f in (out / "tables").glob("*.csv"):
        shutil.copy(f, rep / f.name)
    split = pd.DataFrame(s["split"])
    c = s["config"]
    text = f"""# Results — Federated ICU mortality prediction on eICU-CRD

**Task:** in-hospital death from the first {c['feature_hours']} h of the first ICU stay (stays ≥ {c['min_los_hours']:.0f} h,
age ≥ {c['min_age']}). **Data:** full eICU-CRD via BigQuery — {s['patients']:,} patients, mortality {s['mortality']:.1%}.

**Federated setup:** every hospital with ≥ {c['min_hospital_stays']} patients is a client
({s['hospitals_clients']} clients). {s['hospitals_unseen']} hospitals ({c['unseen_hospital_frac']:.0%}) are held out
completely to test generalisation to new hospitals; {s['hospitals_excluded_small']} smaller hospitals are not used.
Inside client hospitals, patients are split {'/'.join(str(int(x * 100)) for x in c['split'])} (train/val/test).
All neural settings use the same MLP {tuple(c['hidden'])}. FedAvg/FedProx: {c['rounds']} rounds max,
{c['client_frac']:.0%} of clients per round, {c['local_epochs']} local epoch(s), FedProx μ = {c['fedprox_mu']}.

## Data
{md(split)}

![non-IID](figures/non_iid.png)

## Results
{md(res)}

Internal test: ![ROC/PR internal](figures/roc_pr_internal.png)

Unseen hospitals: ![ROC/PR unseen](figures/roc_pr_unseen.png)

![calibration internal](figures/calibration_internal.png) ![calibration unseen](figures/calibration_unseen.png)

## Inside each hospital
AUROC computed separately in every client hospital whose test part has ≥ {c['min_test_deaths']} deaths and
≥ {c['min_test_deaths']} survivors (no per-hospital counts are published). `beats_local_only` = share of these
hospitals where the method is better than the hospital's own local model.

{md(ph_sum)}

![per hospital](figures/per_hospital_auroc.png)

## Federated training
Best round: FedAvg {s['fedavg_best_round']}, FedProx {s['fedprox_best_round']} · centralised best epoch {s['central_best_epoch']}.

![convergence](figures/fl_convergence.png)

---
Simulation on one machine (no real network). Normalisation statistics come from client training rows only — in a
real deployment they would be aggregated as sums from each hospital. Local-only on unseen hospitals = average of all
local models. Runtime {s['runtime_min']} min. Aggregate results only; no patient-level data or model weights in this repo.
"""
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    return text
