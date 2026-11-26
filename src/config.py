from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # --- data: eICU-CRD on BigQuery (physionet-data), full cohort ---
    eicu_dataset: str = ""                # "" = auto-detect (eicu_crd)
    min_age: int = 16
    min_los_hours: float = 24.0           # features use the first 24 h of the ICU stay
    feature_hours: int = 24
    use_vitals: bool = True               # vitalperiodic + vitalaperiodic aggregates (largest tables)
    use_labs: bool = True
    min_hospital_stays: int = 100         # smaller hospitals are not used as clients
    unseen_hospital_frac: float = 0.2     # hospitals held out completely -> external test
    split: tuple = (0.7, 0.15, 0.15)      # inside each training hospital, by patient
    top_dx: int = 40                      # admission diagnoses kept as one-hot, rest = "other"
    seed: int = 42

    # --- model (same MLP for every setting) ---
    hidden: tuple = (128, 64)
    dropout: float = 0.2
    batch_size: int = 256
    lr: float = 1e-3
    central_epochs: int = 40
    patience: int = 6

    # --- federated learning (one hospital = one client) ---
    rounds: int = 200
    client_frac: float = 0.3              # share of clients per round
    local_epochs: int = 1
    local_batch: int = 64
    local_lr: float = 1e-3
    fedprox_mu: float = 0.01
    eval_every: int = 5                   # rounds between validation checks
    fl_patience: int = 8                  # validation checks without improvement -> stop
    local_only_epochs: int = 60
    finetune_epochs: int = 3              # FedAvg + local fine-tuning (personalisation)
    finetune_lr: float = 3e-4

    # --- evaluation ---
    min_test_deaths: int = 5              # per-hospital AUROC only where the test part has >= this many deaths
    n_boot: int = 200

    # --- outputs + checkpoints (private GCS bucket, auto-created) ---
    work_dir: str = "/kaggle/working/eicu_fl"
    cache_dir: str = "/tmp/eicu_fl_cache"
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "eicu-federated-mortality"
    run_name: str = "main"
    local_store: str = ""                 # tests / no GCP
    ckpt_every_min: float = 5.0
    device: str = ""                      # "" = cuda if available

    def datasets(self) -> dict:
        return {"eicu": (self.eicu_dataset, ["eicu_crd", "eicu_crd_2_0"], "patient")}

    def to_dict(self):
        return asdict(self)
