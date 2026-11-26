"""eICU-CRD cohort (BigQuery SQL) + features + the federated split.

One row per patient (first ICU stay), label = in-hospital death. Features come only from the first
`feature_hours` of the ICU stay: APACHE IV day-1 physiology (apacheapsvar), comorbidities (apachepredvar,
no outcome columns), vital-sign and lab aggregates. APACHE IVa predicted mortality is kept as a baseline, not a feature.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

APS = ["intubated", "vent", "dialysis", "eyes", "motor", "verbal", "meds", "urine", "wbc", "temperature",
       "respiratoryrate", "sodium", "heartrate", "meanbp", "ph", "hematocrit", "creatinine", "albumin", "pao2", "pco2",
       "bun", "glucose", "bilirubin", "fio2"]
PRED = ["aids", "hepaticfailure", "lymphoma", "metastaticcancer", "leukemia", "immunosuppression", "cirrhosis",
        "diabetes", "electivesurgery", "readmit", "thrombolytics", "ventday1", "oobventday1", "oobintubday1"]
# feature name -> (eICU labname, aggregates)
LABS = {"lactate": ("lactate", ("max",)), "potassium": ("potassium", ("min", "max")),
        "platelets": ("platelets x 1000", ("min",)), "hgb": ("Hgb", ("min",)), "wbc": ("WBC x 1000", ("max",)),
        "creat": ("creatinine", ("max",)), "bun": ("BUN", ("max",)), "hco3": ("bicarbonate", ("min",)),
        "glucose": ("glucose", ("min", "max")), "inr": ("PT - INR", ("max",)), "bili": ("total bilirubin", ("max",)),
        "sodium": ("sodium", ("min", "max")), "albumin": ("albumin", ("min",)), "ph": ("pH", ("min",)),
        "troponin": ("troponin - I", ("max",)), "aniongap": ("anion gap", ("max",))}
SKEWED = ["lab_lactate_max", "lab_creat_max", "lab_bun_max", "lab_bili_max", "lab_inr_max", "lab_troponin_max",
          "lab_wbc_max", "aps_creatinine", "aps_bun", "aps_bilirubin", "aps_urine", "aps_wbc", "hours_hosp_before_icu"]


def sql(cfg) -> str:
    h = int(cfg.feature_hours * 60)
    lab_cols = ",\n    ".join(
        f"{a.upper()}(IF(labname = '{name}', labresult, NULL)) AS lab_{k}_{a}"
        for k, (name, aggs) in LABS.items() for a in aggs)
    lab_names = ", ".join(f"'{n}'" for n, _ in LABS.values())
    vit = f"""
, vit AS (
  SELECT patientunitstayid AS stay_id,
    AVG(IF(heartrate BETWEEN 20 AND 300, heartrate, NULL)) AS vit_hr_mean,
    MIN(IF(heartrate BETWEEN 20 AND 300, heartrate, NULL)) AS vit_hr_min,
    MAX(IF(heartrate BETWEEN 20 AND 300, heartrate, NULL)) AS vit_hr_max,
    AVG(IF(respiration BETWEEN 2 AND 80, respiration, NULL)) AS vit_rr_mean,
    MAX(IF(respiration BETWEEN 2 AND 80, respiration, NULL)) AS vit_rr_max,
    AVG(IF(sao2 BETWEEN 40 AND 100, sao2, NULL)) AS vit_spo2_mean,
    MIN(IF(sao2 BETWEEN 40 AND 100, sao2, NULL)) AS vit_spo2_min,
    AVG(IF(systemicmean BETWEEN 20 AND 250, systemicmean, NULL)) AS vit_ibp_map_mean,
    MIN(IF(systemicmean BETWEEN 20 AND 250, systemicmean, NULL)) AS vit_ibp_map_min,
    MAX(IF(temperature BETWEEN 30 AND 44, temperature, NULL)) AS vit_temp_max,
    MIN(IF(temperature BETWEEN 30 AND 44, temperature, NULL)) AS vit_temp_min,
    COUNT(*) AS vit_n
  FROM {{eicu}}.vitalperiodic
  WHERE observationoffset BETWEEN 0 AND {h} AND patientunitstayid IN (SELECT stay_id FROM pt)
  GROUP BY 1
), nibp AS (
  SELECT patientunitstayid AS stay_id,
    AVG(IF(noninvasivemean BETWEEN 20 AND 250, noninvasivemean, NULL)) AS vit_nibp_map_mean,
    MIN(IF(noninvasivemean BETWEEN 20 AND 250, noninvasivemean, NULL)) AS vit_nibp_map_min,
    MIN(IF(noninvasivesystolic BETWEEN 30 AND 300, noninvasivesystolic, NULL)) AS vit_nibp_sbp_min
  FROM {{eicu}}.vitalaperiodic
  WHERE observationoffset BETWEEN 0 AND {h} AND patientunitstayid IN (SELECT stay_id FROM pt)
  GROUP BY 1
)""" if cfg.use_vitals else ""
    lab = f"""
, lab AS (
  SELECT patientunitstayid AS stay_id,
    {lab_cols}
  FROM {{eicu}}.lab
  WHERE labresultoffset BETWEEN -360 AND {h} AND labname IN ({lab_names})
    AND patientunitstayid IN (SELECT stay_id FROM pt)
  GROUP BY 1
)""" if cfg.use_labs else ""
    aps = ",\n    ".join(f"a.{c} AS aps_{c}" for c in APS)
    pred = ",\n    ".join(f"pv.{c} AS pv_{c}" for c in PRED)
    joins = ("LEFT JOIN vit ON vit.stay_id = pt.stay_id LEFT JOIN nibp ON nibp.stay_id = pt.stay_id "
             if cfg.use_vitals else "") + ("LEFT JOIN lab ON lab.stay_id = pt.stay_id" if cfg.use_labs else "")
    sel = ("vit.* EXCEPT (stay_id), nibp.* EXCEPT (stay_id)," if cfg.use_vitals else "") + \
          (" lab.* EXCEPT (stay_id)," if cfg.use_labs else "")
    return f"""
WITH pt AS (
  SELECT p.patientunitstayid AS stay_id, p.uniquepid, p.hospitalid,
    CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END AS age,
    IF(p.gender = 'Female', 1, 0) AS female,
    p.unittype, p.unitadmitsource, p.apacheadmissiondx AS admit_dx,
    p.admissionheight AS height, p.admissionweight AS weight,
    -p.hospitaladmitoffset / 60.0 AS hours_hosp_before_icu,
    IF(p.hospitaldischargestatus = 'Expired', 1, 0) AS died
  FROM {{eicu}}.patient p
  WHERE p.hospitaldischargestatus IN ('Alive', 'Expired')
    AND p.unitdischargeoffset >= {int(cfg.min_los_hours * 60)}
    AND (p.age = '> 89' OR SAFE_CAST(p.age AS INT64) >= {cfg.min_age})
  QUALIFY ROW_NUMBER() OVER (PARTITION BY p.uniquepid
                             ORDER BY p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber,
                                      p.patientunitstayid) = 1
), res AS (
  SELECT patientunitstayid AS stay_id, MAX(SAFE_CAST(predictedhospitalmortality AS FLOAT64)) AS apache_iva
  FROM {{eicu}}.apachepatientresult
  WHERE apacheversion = 'IVa'
  GROUP BY 1
){vit}{lab}
SELECT pt.*,
    {aps},
    {pred},
    {sel}
    IF(res.apache_iva >= 0, res.apache_iva, NULL) AS apache_iva
FROM pt
LEFT JOIN {{eicu}}.apacheapsvar a ON a.patientunitstayid = pt.stay_id
LEFT JOIN {{eicu}}.apachepredvar pv ON pv.patientunitstayid = pt.stay_id
LEFT JOIN res ON res.stay_id = pt.stay_id
{joins}
"""


@dataclass
class Data:
    X: np.ndarray                     # float32 features (standardised, imputed)
    y: np.ndarray                     # 1 = died in hospital
    hosp: np.ndarray                  # hospitalid
    part: np.ndarray                  # train / val / test (training hospitals) | unseen
    cols: list
    apache: np.ndarray                # APACHE IVa predicted mortality (baseline), NaN if absent
    clients: list = field(default_factory=list)       # training hospitals (= FL clients)
    excluded_hospitals: int = 0

    def idx(self, part, hosp=None):
        m = self.part == part
        if hosp is not None:
            m &= self.hosp == hosp
        return np.flatnonzero(m)


def _hash01(s: pd.Series, seed: int) -> np.ndarray:
    return (pd.util.hash_pandas_object(s.astype(str) + f"|{seed}", index=False).to_numpy() % 10_000) / 10_000


def build(df: pd.DataFrame, cfg) -> Data:
    df = df.copy()
    for c in [c for c in df if c.startswith("aps_")]:
        df[c] = pd.to_numeric(df[c], errors="coerce").where(lambda v: v >= 0)        # -1 = missing in eICU
    for c in [c for c in df if c.startswith("pv_")]:
        df[c] = pd.to_numeric(df[c], errors="coerce").where(lambda v: v >= 0)
    df["bmi"] = (df.weight / (df.height / 100) ** 2).where(lambda v: v.between(10, 80))
    df["hours_hosp_before_icu"] = df.hours_hosp_before_icu.clip(0, 24 * 30)

    # --- hospitals: clients / unseen / excluded ---
    size = df.groupby("hospitalid").size()
    elig = np.sort(size[size >= cfg.min_hospital_stays].index.to_numpy())
    rng = np.random.default_rng(cfg.seed)
    unseen = set(rng.choice(elig, int(round(len(elig) * cfg.unseen_hospital_frac)), replace=False).tolist())
    clients = [h for h in elig if h not in unseen]
    df = df[df.hospitalid.isin(elig)].reset_index(drop=True)
    u = _hash01(df.uniquepid, cfg.seed)
    a, b = cfg.split[0], cfg.split[0] + cfg.split[1]
    part = np.where(u < a, "train", np.where(u < b, "val", "test")).astype(object)
    part[df.hospitalid.isin(unseen).to_numpy()] = "unseen"
    df["part"] = part
    tr = df.part == "train"

    # --- categorical: vocabularies from training rows only ---
    cats = []
    for c, k in (("unittype", 12), ("unitadmitsource", 12), ("admit_dx", cfg.top_dx)):
        top = df.loc[tr, c].fillna("unknown").value_counts().head(k).index
        v = df[c].fillna("unknown").where(lambda s: s.isin(top), "other")
        cats.append(pd.get_dummies(v, prefix=c, dtype=np.float32))
    num_cols = [c for c in df.columns if c.startswith(("aps_", "pv_", "vit_", "lab_"))] + \
               ["age", "female", "bmi", "hours_hosp_before_icu"]
    num = df[num_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    for c in SKEWED:
        if c in num:
            num[c] = np.log1p(num[c].clip(lower=0))
    # federated-compatible statistics: means/stds = sums over client training rows (no raw data leaves a hospital)
    mu, sd = num[tr].mean(), num[tr].std().replace(0, 1).fillna(1)
    miss = num[tr].isna().mean()
    ind = num.loc[:, miss[miss > 0.05].index].isna().astype(np.float32).add_suffix("_missing")
    z = ((num - mu) / sd).clip(-6, 6).fillna(0).astype(np.float32)
    X = pd.concat([z, ind] + cats, axis=1)
    X = X.loc[:, X[tr].std() > 0]                                 # drop constant columns
    log.info("features: %d (%d numeric, %d missing flags, %d one-hot)", X.shape[1], z.shape[1], ind.shape[1],
             sum(c.shape[1] for c in cats))
    return Data(X=X.to_numpy(np.float32), y=df.died.to_numpy(np.float32), hosp=df.hospitalid.to_numpy(),
                part=df.part.to_numpy(), cols=list(X.columns),
                apache=pd.to_numeric(df.apache_iva, errors="coerce").to_numpy(float),
                clients=[int(h) for h in clients], excluded_hospitals=int((size < cfg.min_hospital_stays).sum()))


def summary(d: Data) -> pd.DataFrame:
    rows = []
    for p in ("train", "val", "test", "unseen"):
        m = d.part == p
        rows.append(dict(part=p, hospitals=len(np.unique(d.hosp[m])), patients=int(m.sum()),
                         deaths=int(d.y[m].sum()), mortality=float(d.y[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)
