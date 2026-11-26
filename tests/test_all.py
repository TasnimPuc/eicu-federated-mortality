"""End-to-end on synthetic eICU-shaped tables: the real BigQuery SQL is transpiled to DuckDB and the full
pipeline (all federated settings, resume, report) runs on CPU in about a minute."""
import shutil

import duckdb
import numpy as np
import pandas as pd
import pytest

from src import cohort
from src.bq import DuckDBSource
from src.config import Config
from src.store import LocalStore


def _tables(seed=0, n_hosp=12, per=160):
    r = np.random.default_rng(seed)
    n = n_hosp * per
    sid = np.arange(1, n + 1)
    hosp = np.repeat(np.arange(100, 100 + n_hosp), per)
    age = r.integers(18, 95, n)
    lact = r.lognormal(0.5, 0.6, n)
    risk = -4 + 0.04 * (age - 60) + 0.8 * np.log(lact) + 0.25 * (hosp % 4) + r.normal(0, .5, n)
    died = r.random(n) < 1 / (1 + np.exp(-risk))
    patient = pd.DataFrame({
        "patientunitstayid": sid, "patienthealthsystemstayid": sid, "uniquepid": [f"p{i}" for i in sid],
        "hospitalid": hosp, "age": np.where(age >= 90, "> 89", age.astype(str)),
        "gender": r.choice(["Male", "Female"], n), "unittype": r.choice(["MICU", "SICU", "CCU-CTICU"], n),
        "unitadmitsource": r.choice(["Emergency Department", "Floor", "Operating Room"], n),
        "apacheadmissiondx": r.choice(["Sepsis, pulmonary", "CHF", "CABG alone", "Overdose"], n),
        "admissionheight": r.normal(170, 10, n), "admissionweight": r.normal(80, 15, n),
        "hospitaladmitoffset": -r.integers(0, 3000, n), "hospitaldischargestatus": np.where(died, "Expired", "Alive"),
        "unitdischargeoffset": r.integers(1440, 10000, n), "hospitaldischargeyear": 2014, "unitvisitnumber": 1})
    patient.loc[:5, "unitdischargeoffset"] = 100                                  # < 24 h -> excluded
    dup = patient.iloc[:20].copy()                                                # second stay of same patients
    dup["patientunitstayid"] += 100_000
    dup["hospitaldischargeyear"] = 2015
    patient = pd.concat([patient, dup])
    aps = pd.DataFrame({"patientunitstayid": sid, **{c: r.normal(1, .3, n).round(2) for c in cohort.APS}})
    aps["creatinine"] = -1                                                       # eICU missing code
    pred = pd.DataFrame({"patientunitstayid": sid, **{c: r.integers(0, 2, n) for c in cohort.PRED}})
    res = pd.DataFrame({"patientunitstayid": np.r_[sid, sid], "apacheversion": ["IV"] * n + ["IVa"] * n,
                        "predictedhospitalmortality": np.r_[np.full(n, .5), np.clip(1 / (1 + np.exp(-risk)) + r.normal(0, .1, n), 0, 1)].astype(str)})
    k = 6
    vit = pd.DataFrame({"patientunitstayid": np.repeat(sid, k), "observationoffset": np.tile(np.arange(k) * 300, n),
                        "heartrate": r.normal(90, 15, n * k), "respiration": r.normal(18, 4, n * k),
                        "sao2": r.normal(96, 2, n * k), "systemicmean": r.normal(80, 10, n * k),
                        "temperature": r.normal(37, .5, n * k)})
    avit = pd.DataFrame({"patientunitstayid": np.repeat(sid, 2), "observationoffset": np.tile([60, 600], n),
                         "noninvasivemean": r.normal(80, 10, 2 * n), "noninvasivesystolic": r.normal(120, 15, 2 * n)})
    labs = []
    for name, _ in cohort.LABS.values():
        labs.append(pd.DataFrame({"patientunitstayid": sid, "labresultoffset": r.integers(-300, 1400, n),
                                  "labname": name, "labresult": lact if name == "lactate" else r.normal(5, 1, n)}))
    return dict(patient=patient, apacheapsvar=aps, apachepredvar=pred, apachepatientresult=res,
                vitalperiodic=vit, vitalaperiodic=avit, lab=pd.concat(labs))


def _source(tmp, store):
    con = duckdb.connect()
    con.execute("CREATE SCHEMA eicu")
    for name, df in _tables().items():
        con.register("tmp_df", df)
        con.execute(f"CREATE TABLE eicu.{name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    return DuckDBSource(con, {"eicu": "eicu"}, store)


def _cfg(tmp, work="o"):
    return Config(work_dir=str(tmp / work), cache_dir=str(tmp / f"cache_{work}"), local_store=str(tmp / "bucket"),
                  min_hospital_stays=50, rounds=6, eval_every=2, central_epochs=3, local_only_epochs=3,
                  n_boot=20, device="cpu", batch_size=128, min_test_deaths=2)


def test_sql_cohort(tmp_path):
    cfg = _cfg(tmp_path)
    store = LocalStore(cfg.local_store, cfg.gcs_prefix)
    df = _source(tmp_path, store).df(cohort.sql(cfg))
    assert df.stay_id.is_unique and df.uniquepid.is_unique                       # one stay per patient
    assert len(df) == 12 * 160 - 6 and not df.stay_id.gt(100_000).any()          # short stays + 2nd stays dropped
    assert df.apache_iva.between(0, 1).all() and df.lab_lactate_max.notna().mean() > .5
    d = cohort.build(df, cfg)
    assert set(d.part) == {"train", "val", "test", "unseen"}
    assert not set(d.hosp[d.part == "unseen"]) & set(d.clients)                  # unseen hospitals never train
    assert np.isfinite(d.X).all() and "aps_creatinine" not in d.cols             # all -1 -> missing -> constant -> dropped


def test_pipeline_and_resume(tmp_path):
    from src.pipeline import run
    cfg = _cfg(tmp_path)
    s = run(cfg, source=_source(tmp_path, LocalStore(cfg.local_store, cfg.gcs_prefix)))
    methods = {r["method"] for r in s["results"]}
    assert {"FedAvg", "FedProx", "Local only", "Centralised MLP", "APACHE IVa", "FedAvg + local fine-tune"} <= methods
    rep = (tmp_path / "o" / "report" / "REPORT.md").read_text()
    assert "Unseen hospitals" in rep and (tmp_path / "o" / "model" / "fedavg.pth").exists()
    assert list((tmp_path / "bucket").rglob("data/*/_SUCCESS"))
    # new session, same bucket: no BigQuery, no training repeated, same numbers
    cfg2 = _cfg(tmp_path, "o2")
    s2 = run(cfg2, source=_source(tmp_path, LocalStore(cfg2.local_store, cfg2.gcs_prefix)))
    a = pd.DataFrame(s["results"]).set_index(["method", "eval_set"]).auroc
    b = pd.DataFrame(s2["results"]).set_index(["method", "eval_set"]).auroc
    assert np.allclose(a, b.loc[a.index])


def test_notebook_steps(tmp_path):
    """The Kaggle notebook cells (generated from pipeline.py) run end-to-end."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    cfg = _cfg(tmp_path)
    ns = exec_steps(root / "src" / "pipeline.py", cfg,
                    source=_source(tmp_path, LocalStore(cfg.local_store, cfg.gcs_prefix)))
    assert ns["result"]["patients"] > 1000
