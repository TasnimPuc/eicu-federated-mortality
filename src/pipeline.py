"""BigQuery (eICU-CRD, full) -> features + federated split -> baselines -> centralised / local-only / FedAvg /
FedProx / personalised FedAvg -> internal + unseen-hospital evaluation -> report + .pth (bucket only)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import cohort, evaluate, fl
from .bq import BigQuerySource, materialize, read
from .config import Config
from .metrics import md, plot_calibration, plot_roc_pr
from .trainer import history

log = logging.getLogger("eicu_fl")


def run(cfg: Config, source=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("google", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for sub in ("figures", "model", "report", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    from .store import make_store
    store = make_store(cfg)
    src = source or BigQuerySource(cfg, store, cfg.datasets())
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("device: %s | bucket: %s", device, store.uri())

    # %% Cohort from BigQuery | Full eICU-CRD: first ICU stay per patient, ≥24 h stay, first-24 h features. The query runs once; the Parquet result is cached in your bucket, so re-runs skip BigQuery.
    # show: df.groupby("died").size().rename("patients").to_frame()
    paths = materialize(src, store, "eicu_cohort", cohort.sql(cfg), cfg.cache_dir)
    df = read(paths)
    log.info("cohort: %d patients, %d hospitals, mortality %.2f%%", len(df), df.hospitalid.nunique(), 100 * df.died.mean())

    # %% Features + federated split | Each hospital = one client. 20% of hospitals are held out completely ("unseen"); inside the others, patients are split 70/15/15.
    # show: cohort.summary(d)
    d = cohort.build(df, cfg)
    X = torch.tensor(d.X, device=device)
    Y = torch.tensor(d.y, device=device)
    fp = hashlib.sha1(json.dumps([len(d.y), d.X.shape[1], float(d.X.sum()), cfg.seed, list(cfg.hidden),
                                  cfg.dropout]).encode()).hexdigest()[:8]
    key = lambda name: f"ckpt/{cfg.run_name}-{fp}/{name}"
    evaluate.plot_noniid(d, out / "figures" / "non_iid.png")
    preds = {}

    # %% Baselines | APACHE IVa predicted mortality (the clinical score shipped with eICU) and a centralised logistic regression.
    # show: pd.Series({"APACHE IVa available": f"{np.isfinite(d.apache).mean():.1%} of patients"})
    from sklearn.linear_model import LogisticRegression
    preds["APACHE IVa"] = d.apache.copy()
    tr = d.idx("train")
    lr = LogisticRegression(C=0.5, max_iter=3000).fit(d.X[tr], d.y[tr])
    preds["LogReg (centralised)"] = lr.predict_proba(d.X)[:, 1]

    # %% Centralised MLP (resumable) | All training data pooled — the upper bound federated learning tries to reach. Checkpoints every few minutes + every epoch.
    # show: history(st_c, "val_auroc")
    m_central, st_c = fl.train_central(cfg, d, X, Y, device, store, key("central"))
    preds["Centralised MLP"] = fl.predict(m_central, X)

    # %% Local-only models (resumable) | Every hospital trains alone on its own patients. Finished hospitals are saved; a new session continues with the next one.
    # show: pd.Series({"hospitals trained": len(local_states)})
    local_states = fl.train_local_only(cfg, d, X, Y, device, store, key("local"))
    p_local = fl.predict_per_client(cfg, d, X, local_states, "test", device)
    w = fl.new_model(cfg, X.shape[1], device)
    ens = []
    for s in local_states.values():                           # unseen hospitals: average of all local models
        w.load_state_dict(s)
        ens.append(fl.predict(w, X, d.idx("unseen")))
    p_local[d.idx("unseen")] = np.mean(ens, axis=0) if ens else np.nan
    preds["Local only"] = p_local

    # %% FedAvg (resumable) | Each round a random 30% of hospitals train locally for one epoch; the server averages the weights (weighted by hospital size). Saved every few rounds.
    # show: pd.DataFrame(st_avg["history"]).tail(10)
    m_avg, st_avg = fl.train_federated(cfg, d, X, Y, device, store, key("fedavg"), "fedavg")
    preds["FedAvg"] = fl.predict(m_avg, X)

    # %% FedProx (resumable) | FedAvg plus a proximal term (μ) that keeps local updates close to the global model — designed for non-IID clients.
    # show: pd.DataFrame(st_prox["history"]).tail(10)
    m_prox, st_prox = fl.train_federated(cfg, d, X, Y, device, store, key("fedprox"), "fedprox")
    preds["FedProx"] = fl.predict(m_prox, X)

    # %% Personalised FedAvg | The global FedAvg model fine-tuned for a few epochs inside each hospital (internal test only).
    # show: pd.Series({"personalised hospitals": len(ft_states)})
    ft_states = fl.finetune(cfg, d, X, Y, m_avg, device)
    preds["FedAvg + local fine-tune"] = fl.predict_per_client(cfg, d, X, ft_states, "test", device)

    # %% Evaluate | Internal test (training hospitals) and hospitals never seen in training. 95% CIs by bootstrap.
    # show: res
    # show: ph_sum
    res = evaluate.results_table(d, preds, cfg)
    res.to_csv(out / "tables" / "results.csv", index=False)
    ph = evaluate.per_hospital(d, preds, cfg.min_test_deaths)
    ph_sum = evaluate.per_hospital_summary(ph)
    ph_sum.to_csv(out / "tables" / "per_hospital_summary.csv", index=False)
    evaluate.plot_per_hospital(ph, out / "figures" / "per_hospital_auroc.png")
    evaluate.plot_convergence({"FedAvg": st_avg["history"], "FedProx": st_prox["history"]},
                              st_c.best, out / "figures" / "fl_convergence.png")
    for part, fname in (("test", "internal"), ("unseen", "unseen")):
        m = d.part == part
        cur = {k: (d.y[m & ~np.isnan(p)], p[m & ~np.isnan(p)]) for k, p in preds.items()
               if k != "APACHE IVa" and (m & ~np.isnan(p)).any()}
        plot_roc_pr(cur, out / "figures" / f"roc_pr_{fname}.png", "death")
        plot_calibration(cur, out / "figures" / f"calibration_{fname}.png")

    # %% Export + report | `.pth` files go to /kaggle/working and your private bucket only (PhysioNet DUA: no weights on GitHub). The report has aggregate numbers only.
    # show: pd.Series(summary["models"])
    md_dir = out / "model"
    meta = {"columns": d.cols, "hidden": list(cfg.hidden), "dropout": cfg.dropout, "label": "in-hospital death"}
    files = {"central_mlp.pth": m_central.state_dict(), "fedavg.pth": m_avg.state_dict(),
             "fedprox.pth": m_prox.state_dict()}
    for f, s in files.items():
        torch.save({"state_dict": s, **meta}, md_dir / f)
    torch.save({"state_dicts": local_states, **meta}, md_dir / "local_models.pth")
    torch.save({"state_dicts": ft_states, **meta}, md_dir / "fedavg_finetuned.pth")
    summary = dict(patients=len(d.y), hospitals_clients=len(d.clients),
                   hospitals_unseen=int(len(np.unique(d.hosp[d.part == "unseen"]))),
                   hospitals_excluded_small=d.excluded_hospitals, features=len(d.cols),
                   mortality=float(d.y.mean()), split=cohort.summary(d).to_dict("records"),
                   central_best_epoch=st_c.best_epoch, fedavg_best_round=st_avg["best_round"],
                   fedprox_best_round=st_prox["best_round"], results=res.to_dict("records"),
                   per_hospital=ph_sum.to_dict("records"), runtime_min=round((time.time() - t0) / 60, 1),
                   config=cfg.to_dict(), models={f: str(md_dir / f) for f in list(files) + ["local_models.pth",
                                                                                         "fedavg_finetuned.pth"]})
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    from .report import build as build_report
    build_report(out, res, ph_sum, summary)
    store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
    store.put_dir(md_dir, f"runs/{cfg.run_name}/model")
    log.info("DONE in %.1f min", summary["runtime_min"])
    return summary
