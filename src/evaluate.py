from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import binary, bootstrap_ci, suppress


def results_table(d, preds: dict, cfg) -> pd.DataFrame:
    """preds: {method: probability array over all rows (NaN = not scored)} -> metrics per method x eval set."""
    rows = []
    for method, p in preds.items():
        for part, name in (("test", "internal test (training hospitals)"), ("unseen", "unseen hospitals")):
            m = (d.part == part) & ~np.isnan(p)
            if m.sum() == 0:
                continue
            r = dict(method=method, eval_set=name, **binary(d.y[m], p[m]))
            lo, hi = bootstrap_ci(d.y[m], p[m], n=cfg.n_boot, seed=cfg.seed)
            r["auroc_95ci"] = f"{lo:.3f}–{hi:.3f}" if not np.isnan(lo) else "–"
            rows.append(r)
    cols = ["method", "eval_set", "n", "n_pos", "auroc", "auroc_95ci", "auprc", "brier", "ece"]
    return suppress(pd.DataFrame(rows)[cols]).rename(columns={"n_pos": "deaths"})


def per_hospital(d, preds: dict, min_deaths: int) -> pd.DataFrame:
    """AUROC inside every training hospital whose test part has >= min_deaths deaths and survivors."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for h in np.unique(d.hosp[d.part == "test"]):
        m = (d.part == "test") & (d.hosp == h)
        y = d.y[m]
        if y.sum() < min_deaths or (len(y) - y.sum()) < min_deaths:
            continue
        for method, p in preds.items():
            pm = p[m]
            if not np.isnan(pm).any():
                rows.append(dict(hospital=h, method=method, auroc=roc_auc_score(y, pm)))
    return pd.DataFrame(rows)


def per_hospital_summary(ph: pd.DataFrame, ref: str = "Local only") -> pd.DataFrame:
    if not len(ph):
        return pd.DataFrame()
    w = ph.pivot(index="hospital", columns="method", values="auroc")
    rows = []
    for m in w.columns:
        v = w[m].dropna()
        r = dict(method=m, hospitals=len(v), median_auroc=v.median(), q25=v.quantile(.25), q75=v.quantile(.75),
                 worst_auroc=v.min())
        if ref in w and m != ref:
            both = w[[m, ref]].dropna()
            r[f"beats_{ref.lower().replace(' ', '_')}"] = float((both[m] > both[ref]).mean()) if len(both) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def plot_per_hospital(ph: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(ph):
        return
    order = list(dict.fromkeys(ph.method))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([ph[ph.method == m].auroc for m in order], showmeans=True)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20, ha="right", fontsize=8)
    ax.set(ylabel="AUROC inside one hospital", title="Per-hospital discrimination (internal test)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(histories: dict, central_auc: float, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, h in histories.items():
        h = pd.DataFrame(h)
        if len(h):
            ax.plot(h["round"], h.val_auroc, label=name)
    if central_auc == central_auc:
        ax.axhline(central_auc, ls="--", c="k", lw=.8, label="centralised (best val)")
    ax.set(xlabel="communication round", ylabel="validation AUROC", title="Federated training")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_noniid(d, path):
    """How different the hospitals are (binned, no per-hospital counts are shown)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.isin(d.hosp, d.clients)
    g = pd.DataFrame({"h": d.hosp[m], "y": d.y[m]}).groupby("h").y.agg(["size", "mean"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].hist(g["size"], bins=30, color="#4C78A8")
    ax[0].set(xlabel="patients per hospital", ylabel="hospitals", title="Client size")
    ax[1].hist(g["mean"] * 100, bins=30, color="#F58518")
    ax[1].set(xlabel="in-hospital mortality (%)", ylabel="hospitals", title="Label distribution per client")
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
