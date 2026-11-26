"""Centralised, local-only, FedAvg, FedProx and FedAvg + local fine-tuning — all with the same MLP.

Every training mode is resumable from the bucket:
* centralised: `trainer.fit` (mid-epoch resume),
* FedAvg / FedProx: global model + round + history saved; client sampling and batch order depend only on
  (seed, round, client), so a resumed run is identical to an uninterrupted one,
* local-only: finished hospitals are stored; a new session continues with the next hospital.
"""
from __future__ import annotations

import copy
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .trainer import Checkpointer, TensorBatches, fit

log = logging.getLogger(__name__)


class MLP(nn.Module):
    def __init__(self, d_in, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def new_model(cfg, d_in, device):
    torch.manual_seed(cfg.seed)
    return MLP(d_in, cfg.hidden, cfg.dropout).to(device)


@torch.no_grad()
def predict(model, X: torch.Tensor, idx=None, bs: int = 65536) -> np.ndarray:
    model.eval()
    X = X if idx is None else X[torch.as_tensor(idx, device=X.device)]
    return np.concatenate([torch.sigmoid(model(X[i:i + bs])).cpu().numpy() for i in range(0, len(X), bs)]) \
        if len(X) else np.zeros(0)


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")


# ----------------------------------------------------------------------------- centralised
def train_central(cfg, d, X, Y, device, store, key):
    tr, va = d.idx("train"), d.idx("val")
    model = new_model(cfg, X.shape[1], device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    batches = TensorBatches({"x": X[tr], "y": Y[tr]}, cfg.batch_size, cfg.seed, device)

    def loss_fn(m, b):
        return F.binary_cross_entropy_with_logits(m(b["x"]), b["y"])

    def evaluate(m):
        p = predict(m, X, va)
        return {"val_auroc": _auc(d.y[va], p), "val_loss": float(F.binary_cross_entropy(
            torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(d.y[va])))}
    return fit(model, opt, epochs=cfg.central_epochs, batches=batches, loss_fn=loss_fn, evaluate=evaluate,
               ckpt=Checkpointer(store, key, f"{cfg.work_dir}/ckpt/central"), metric="val_auroc",
               patience=cfg.patience, ckpt_every_min=cfg.ckpt_every_min, log_every=0)


# ----------------------------------------------------------------------------- client update
def _client_update(model, global_state, X, Y, idx, cfg, gen, mu=0.0, epochs=None, lr=None):
    model.load_state_dict(global_state)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr or cfg.local_lr)
    g0 = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    idx = torch.as_tensor(idx, device=X.device)
    for _ in range(epochs or cfg.local_epochs):
        perm = idx[torch.randperm(len(idx), generator=gen).to(X.device)]
        for s in range(0, len(perm), cfg.local_batch):
            b = perm[s:s + cfg.local_batch]
            loss = F.binary_cross_entropy_with_logits(model(X[b]), Y[b])
            if mu > 0:
                loss = loss + mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), g0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_federated(cfg, d, X, Y, device, store, key, algo="fedavg"):
    """FedAvg (McMahan et al. 2017) / FedProx (Li et al. 2020). Server: weighted average by client size."""
    mu = cfg.fedprox_mu if algo == "fedprox" else 0.0
    ck = Checkpointer(store, key, f"{cfg.work_dir}/ckpt/{algo}")
    model = new_model(cfg, X.shape[1], device)
    worker = copy.deepcopy(model)
    cidx = {h: d.idx("train", h) for h in d.clients}
    cidx = {h: i for h, i in cidx.items() if len(i)}
    va = d.idx("val")
    st = ck.load("last.pt") or {"round": 0, "history": [], "best": -1.0, "best_round": 0, "bad": 0, "done": False,
                                "model": model.state_dict()}
    if st["round"]:
        log.info("[%s] RESUME from bucket checkpoint at round %d", algo, st["round"])
    model.load_state_dict(st["model"])
    gstate = {k: v.to(device) for k, v in st["model"].items()}
    clients = np.array(sorted(cidx))
    m = max(1, int(round(cfg.client_frac * len(clients))))
    t_save, t0 = time.time(), time.time()
    while not st["done"] and st["round"] < cfg.rounds:
        r = st["round"]
        pick = np.random.default_rng(cfg.seed * 100_003 + r).choice(clients, m, replace=False)
        torch.manual_seed(cfg.seed * 100_003 + r)                 # dropout: same result after a resume
        acc, tot = None, 0
        for h in pick:
            gen = torch.Generator().manual_seed(int(cfg.seed * 1_000_003 + r * 10_007 + int(h)))
            s = _client_update(worker, gstate, X, Y, cidx[h], cfg, gen, mu=mu)
            n = len(cidx[h])
            acc = {k: v.float() * n for k, v in s.items()} if acc is None else {k: acc[k] + v.float() * n for k, v in s.items()}
            tot += n
        gstate = {k: (acc[k] / tot).to(v.dtype) for k, v in gstate.items()}
        st["round"] = r + 1
        if st["round"] % cfg.eval_every == 0 or st["round"] == cfg.rounds:
            model.load_state_dict(gstate)
            auc = _auc(d.y[va], predict(model, X, va))
            st["history"].append({"round": st["round"], "val_auroc": auc, "minutes": round((time.time() - t0) / 60, 2)})
            if auc > st["best"]:
                st.update(best=auc, best_round=st["round"], bad=0)
                ck.save({"model": {k: v.cpu() for k, v in gstate.items()}, "round": st["round"]}, "best.pt")
            else:
                st["bad"] += 1
            log.info("[%s] round %d val AUROC %.4f (best %.4f @ %d)", algo, st["round"], auc, st["best"], st["best_round"])
            if st["bad"] >= cfg.fl_patience:
                log.info("[%s] early stop", algo)
                st["done"] = True
        if st["done"] or time.time() - t_save > cfg.ckpt_every_min * 60 or st["round"] % cfg.eval_every == 0:
            st["model"] = {k: v.cpu() for k, v in gstate.items()}
            ck.save(st, "last.pt")
            t_save = time.time()
    st["done"] = True
    st["model"] = {k: v.cpu() for k, v in gstate.items()}
    ck.save(st, "last.pt")
    best = ck.load("best.pt")
    model.load_state_dict(best["model"] if best else st["model"])
    return model.eval(), st


# ----------------------------------------------------------------------------- local-only
def train_local_only(cfg, d, X, Y, device, store, key):
    """Each hospital trains alone (early stopping on its own validation part). Returns {hospital: state_dict}."""
    ck = Checkpointer(store, key, f"{cfg.work_dir}/ckpt/local")
    st = ck.load("last.pt") or {"models": {}}
    if st["models"]:
        log.info("[local] RESUME: %d/%d hospitals already trained", len(st["models"]), len(d.clients))
    worker = new_model(cfg, X.shape[1], device)
    init = {k: v.clone() for k, v in worker.state_dict().items()}
    t_save = time.time()
    for h in d.clients:
        if h in st["models"]:
            continue
        tr, va = d.idx("train", h), d.idx("val", h)
        if not len(tr):
            continue
        gen = torch.Generator().manual_seed(int(cfg.seed * 7 + int(h)))
        torch.manual_seed(int(cfg.seed * 7 + int(h)))
        state, best, best_state, bad = init, -1.0, init, 0
        for ep in range(cfg.local_only_epochs):
            state = _client_update(worker, state, X, Y, tr, cfg, gen, epochs=1, lr=cfg.lr)
            if 0 < d.y[va].sum() < len(va):
                worker.load_state_dict(state)
                auc = _auc(d.y[va], predict(worker, X, va))
                if auc > best:
                    best, best_state, bad = auc, state, 0
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break
            else:                                   # no deaths in this hospital's validation part
                best_state = state
        st["models"][h] = {k: v.cpu() for k, v in best_state.items()}
        if time.time() - t_save > cfg.ckpt_every_min * 60:
            ck.save(st, "last.pt")
            t_save = time.time()
    ck.save(st, "last.pt")
    return st["models"]


def finetune(cfg, d, X, Y, global_model, device):
    """FedAvg + a few local epochs per hospital (cheap, no checkpoint needed). Returns {hospital: state_dict}."""
    worker = copy.deepcopy(global_model)
    g = {k: v.clone() for k, v in global_model.state_dict().items()}
    out = {}
    for h in d.clients:
        tr = d.idx("train", h)
        if len(tr):
            gen = torch.Generator().manual_seed(int(cfg.seed * 13 + int(h)))
            torch.manual_seed(int(cfg.seed * 13 + int(h)))
            out[h] = _client_update(worker, g, X, Y, tr, cfg, gen, epochs=cfg.finetune_epochs, lr=cfg.finetune_lr)
    return out


def predict_per_client(cfg, d, X, states: dict, part: str, device) -> np.ndarray:
    """Predictions where every row of `part` is scored by its own hospital's model."""
    p = np.full(len(d.y), np.nan)
    w = new_model(cfg, X.shape[1], device)
    for h, s in states.items():
        i = d.idx(part, h)
        if len(i):
            w.load_state_dict(s)
            p[i] = predict(w, X, i)
    return p
