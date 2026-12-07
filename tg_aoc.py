#!/usr/bin/env python3
"""
TG-AOC: Trust-Gated AOC-IDS
===========================

Single-file, runnable implementation of the architecture specified in
"TG-AOC: Audit and Final Architecture for Trust-Gated Online Contrastive IDS".

It runs on top of the data folders shipped with the baseline repository
(https://github.com/pragativerma31/AOC-IDS): NSL_pre_data/ and UNSW_pre_data/.

Stages (all switchable for ablation):
  S0  Frozen leakage-safe preprocessing (log1p on heavy-tailed counts, min-max fit on seed only)
  S1  AOC backbone (same topology) trained with weighted CRC (diagonal fixed) + optional recon head
  S2  Multi-prototype normal-density decision head + logistic fusion (calibrated posterior)
  S3  Drift monitor: classifier two-sample test (C2ST) on re-embedded reference, density-ratio weights
  S4  Mondrian weighted-conformal possibilistic triage: ACCEPT / QUARANTINE / REVIEW
  S5  Controlled update: pool re-labeling, class-balanced batches, conformal-margin weights, no random flip
  S6  Off-path XAI: Integrated Gradients on REVIEW samples, completeness gap as fidelity metric

Protocols:
  p1  paper-faithful: 20% labeled seed, remaining 80% of the train file streamed (random order),
      final evaluation on the test file.
  p2  prequential shift: remaining train stream followed by the test file as a stream; every chunk is
      predicted BEFORE the model updates on it; metrics are computed on the test part of the stream.

Examples
  python tg_aoc.py --dataset nsl  --preset tgaoc    --protocol p1
  python tg_aoc.py --dataset nsl  --preset baseline --protocol p1      # AOC-IDS behaviour, same harness
  python tg_aoc.py --dataset unsw --preset tgaoc    --protocol p2
  python tg_aoc.py --dataset nsl  --preset tgaoc --no_relabel           # ablation
  python tg_aoc.py --dataset nsl  --preset tgaoc --seeds 1 --max_chunks 3   # smoke test
  python tg_aoc.py --dataset unsw --preset tgaoc --resume               # continue an interrupted run

Requirements: python>=3.9, numpy, pandas, scikit-learn, scipy, torch (CPU or CUDA).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as sopt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # lets the numpy-only components be imported and tested without torch
    torch = None
    nn = None
    F = None


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------

PRESETS = {
    # Reproduces AOC-IDS decision logic inside this harness (for apples-to-apples comparison, esp. P2).
    "baseline": dict(preproc="perfile", head="gauss2", gate="flip", relabel=False, recon=False,
                     faithful_crc=True, balanced=False, weighted=False, alarm="posterior",
                     score="posterior", normal_fit="accepted", admit_review=False),
    # Full TG-AOC.
    "tgaoc": dict(preproc="seed_log", head="density", gate="conformal", relabel=True, recon=True,
                  faithful_crc=False, balanced=True, weighted=True, alarm="oneclass",
                  score="density", normal_fit="seed", admit_review=True),
}

DATASET_DEFAULTS = {
    "nsl": dict(epoch0=4, epoch1=1, interval=2000, flip=0.20),
    "unsw": dict(epoch0=300, epoch1=3, interval=2784, flip=0.05),
}

ONEHOT_PREFIXES = {
    "nsl": ("protocol_type_", "service_", "flag_"),
    "unsw": ("proto_", "service_", "state_"),
}


@dataclass
class Config:
    dataset: str = "nsl"
    data_root: str = "."
    protocol: str = "p1"
    preset: str = "tgaoc"
    # architecture switches
    preproc: str = "seed_log"     # seed_log | perfile
    head: str = "density"         # density | gauss2
    gate: str = "conformal"       # conformal | all | flip
    relabel: bool = True
    recon: bool = True
    faithful_crc: bool = False    # True = original code's diagonal handling
    balanced: bool = True
    weighted: bool = True         # weighted (covariate-shift) conformal
    alarm: str = "posterior"      # posterior | conformal (posterior OR normal excluded) | oneclass
    score: str = "density"        # conformal nonconformity: density (per-class densities) | posterior
    normal_fit: str = "accepted"  # normal density fit on: accepted (seed + accepted normals) | seed (seed only)
    admit_review: bool = False    # train on REVIEW samples as attacks (their normal p-value is <= eps)
    # baseline training settings (kept identical to the paper; not tuned here)
    epoch0: int = 4
    epoch1: int = 1
    interval: int = 2000
    flip: float = 0.20
    lr: float = 1e-3
    bs: int = 128
    tau: float = 0.02
    stream_frac: float = 0.8
    # trust-layer constants (derived, not tuned: see the document)
    eps: float = 0.05             # per-class admitted-error bound = report's 95% target
    holdout_frac: float = 0.30    # share of the labeled seed held out (half fusion, half conformal cal.)
    k_max: int = 6                # BIC search range for normal prototypes
    reg_covar: float = 1e-4       # numerical covariance floor on the unit sphere
    gmm_max_fit: int = 20000
    drift_max: int = 20000
    w_clip: float = 20.0          # standard truncation of density-ratio weights
    # run control
    seeds: int = 5
    seed0: int = 5009
    max_chunks: int = 0
    xai: bool = True
    ig_steps: int = 32
    ig_max: int = 64
    out_dir: str = "tgaoc_runs"
    tag: str = ""                 # output sub-folder; empty = derived from the switches (run_tag)
    resume: bool = False          # skip seeds already present in results.json
    device: str = "auto"


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------------------------
# Data and S0: frozen leakage-safe preprocessing
# ----------------------------------------------------------------------------------------------

def load_dataset(name: str, root: str) -> dict:
    root = Path(root)
    if name == "nsl":
        tr = pd.read_csv(root / "NSL_pre_data" / "PKDDTrain+.csv")
        te = pd.read_csv(root / "NSL_pre_data" / "PKDDTest+.csv")
        ytr = (tr["labels2"] != "normal").to_numpy(np.int64)
        yte = (te["labels2"] != "normal").to_numpy(np.int64)
        ftr = tr["labels5"].astype(str).to_numpy()
        fte = te["labels5"].astype(str).to_numpy()
        Xtr = tr.drop(columns=["labels2", "labels5"])
        Xte = te.drop(columns=["labels2", "labels5"])
    elif name == "unsw":
        tr = pd.read_csv(root / "UNSW_pre_data" / "UNSWTrain.csv")
        te = pd.read_csv(root / "UNSW_pre_data" / "UNSWTest.csv")
        ytr = tr["label"].to_numpy(np.int64)
        yte = te["label"].to_numpy(np.int64)
        ftr = np.where(ytr == 1, "attack", "normal")
        fte = np.where(yte == 1, "attack", "normal")
        Xtr = tr.drop(columns=["label"])
        Xte = te.drop(columns=["label"])
    else:
        raise ValueError("dataset must be 'nsl' or 'unsw'")
    Xte = Xte[Xtr.columns]
    return dict(Xtr=Xtr.to_numpy(np.float64), Xte=Xte.to_numpy(np.float64), ytr=ytr, yte=yte,
                ftr=ftr, fte=fte, cols=list(Xtr.columns))


class FrozenPreprocessor:
    """seed_log: log1p on non-binary columns whose seed max exceeds 1 (byte/packet counts),
    then min-max with statistics of the labeled seed only, frozen for the whole run.
    Values outside the seed range are kept (they are novelty evidence), not clipped.
    perfile: the released code's behaviour (a fresh MinMaxScaler per file), for faithful baselines."""

    def __init__(self, mode: str):
        assert mode in ("seed_log", "perfile")
        self.mode = mode

    def fit(self, X_seed: np.ndarray) -> "FrozenPreprocessor":
        if self.mode == "perfile":
            return self
        binary = np.all((X_seed == 0.0) | (X_seed == 1.0), axis=0)
        self.heavy = (~binary) & (X_seed.max(axis=0) > 1.0)
        Z = self._log(X_seed)
        self.lo = Z.min(axis=0)
        rng = Z.max(axis=0) - self.lo
        self.rng = np.where(rng > 0, rng, 1.0)
        return self

    def _log(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64, copy=True)
        h = X[:, self.heavy]
        X[:, self.heavy] = np.sign(h) * np.log1p(np.abs(h))
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mode == "perfile":
            lo = X.min(axis=0)
            rng = X.max(axis=0) - lo
            rng = np.where(rng > 0, rng, 1.0)
            return ((X - lo) / rng).astype(np.float32)
        return ((self._log(X) - self.lo) / self.rng).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# S1: backbone and weighted CRC loss
# ----------------------------------------------------------------------------------------------

if torch is not None:

    class AOCNet(nn.Module):
        """Same topology as the baseline AE ([121,64,32,64,121] / [196,128,64,128,196]).
        Optional third head reconstructs x from z and is trained with MSE on trusted normals only;
        it gives the 'reconstruction error' signal a defined meaning and regularises the encoder
        against discarding information that seen attacks never needed."""

        def __init__(self, d: int, recon: bool):
            super().__init__()
            p2 = 2 ** round(math.log2(d))
            h1, h2 = p2 // 2, p2 // 4
            self.encoder = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2))
            self.decoder = nn.Sequential(nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))
            self.recon = (nn.Sequential(nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))
                          if recon else None)

        def forward(self, x):
            z = self.encoder(x)
            u = self.decoder(z)
            r = self.recon(z) if self.recon is not None else None
            return z, u, r

    class WeightedCRC(nn.Module):
        """CRC loss (paper Eq. 1-2) with per-sample weights.
        L_ij = -log( e^{s_ij/t} / (e^{s_ij/t} + sum_{i',k} w_i' w_k e^{s_i'k/t}) ),
        averaged over normal pairs i != j with weights w_i w_j, scaled by t (as in the released code).
        With all weights = 1 and faithful=False this is exactly Eq. (1)-(2).
        faithful=True reproduces the released code: diagonal logits set to 0 and kept as positives."""

        def __init__(self, tau: float, faithful: bool = False):
            super().__init__()
            self.tau = tau
            self.faithful = faithful

        def forward(self, feats, y, w=None):
            f = F.normalize(feats, p=2, dim=1)
            if w is None:
                w = torch.ones(len(y), device=f.device)
            n = y == 0
            a = ~n
            if n.sum() < 2 or a.sum() == 0:
                return f.sum() * 0.0
            logits = f @ f.T / self.tau
            if self.faithful:
                eye = torch.eye(len(y), device=f.device, dtype=torch.bool)
                logits = logits.masked_fill(eye, 0.0)
            l_nn = logits[n][:, n]
            l_na = logits[n][:, a]
            wn, wa = w[n], w[a]
            log_wpair = torch.log(wn[:, None] * wa[None, :] + 1e-12)
            G = torch.logsumexp((l_na + log_wpair).reshape(-1), dim=0)
            log_prob = l_nn - torch.logaddexp(l_nn, G)
            pw = wn[:, None] * wn[None, :]
            if not self.faithful:
                pw = pw * (1.0 - torch.eye(len(wn), device=f.device))
            loss = -(log_prob * pw).sum() / pw.sum().clamp_min(1e-12)
            return loss * self.tau


def make_batches(y: np.ndarray, bs: int, balanced: bool, rng: np.random.Generator):
    N = len(y)
    nb = max(1, math.ceil(N / bs))
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if not balanced or len(i0) == 0 or len(i1) == 0:
        p = rng.permutation(N)
        return [p[k * bs:(k + 1) * bs] for k in range(nb)]
    h0 = bs // 2
    h1 = bs - h0
    p0 = np.resize(rng.permutation(i0), nb * h0)
    p1 = np.resize(rng.permutation(i1), nb * h1)
    return [np.concatenate([p0[k * h0:(k + 1) * h0], p1[k * h1:(k + 1) * h1]]) for k in range(nb)]


def train_epochs(model, opt, crc, X_t, y: np.ndarray, w: np.ndarray, epochs: int, cfg: Config,
                 rng: np.random.Generator, label: str = "") -> None:
    """label: if given, progress is printed about every 10% of the epochs (used for long trainings,
    e.g. the 300 initial epochs on UNSW, which otherwise run for minutes without output)."""
    if epochs <= 0:
        return
    model.train()
    dev = X_t.device
    y_t = torch.as_tensor(y, device=dev, dtype=torch.long)
    w_t = torch.as_tensor(w, device=dev, dtype=torch.float32)
    log_every = max(1, epochs // 10)
    t0 = time.time()
    loss_sum, n_steps = torch.zeros((), device=dev), 0
    for ep in range(epochs):
        for b in make_batches(y, cfg.bs, cfg.balanced, rng):
            bt = torch.as_tensor(b, device=dev, dtype=torch.long)
            xb, yb, wb = X_t[bt], y_t[bt], w_t[bt]
            z, u, r = model(xb)
            loss = crc(z, yb, wb) + crc(u, yb, wb)
            if r is not None:
                nm = yb == 0
                if nm.any():
                    err = ((r[nm] - xb[nm]) ** 2).mean(dim=1)
                    loss = loss + (err * wb[nm]).sum() / wb[nm].sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if label:
                loss_sum += loss.detach()
                n_steps += 1
        if label and ((ep + 1) % log_every == 0 or ep + 1 == epochs):
            el = time.time() - t0
            eta = el / (ep + 1) * (epochs - ep - 1)
            print(f"    {label}: epoch {ep + 1}/{epochs} loss={(loss_sum / max(n_steps, 1)).item():.4f} "
                  f"elapsed {el:.0f}s, ~{eta:.0f}s left", flush=True)
            loss_sum, n_steps = torch.zeros((), device=dev), 0  # next print = mean loss since this one


def embed(model, X, device, bs: int = 16384) -> dict:
    """Unit-normalised encoder (en) and decoder (de) embeddings + reconstruction error, as numpy."""
    model.eval()
    en, de, rec = [], [], []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = X[s:s + bs]
            if not torch.is_tensor(xb):
                xb = torch.as_tensor(xb, device=device)
            z, u, r = model(xb)
            en.append(F.normalize(z, dim=1).cpu().numpy())
            de.append(F.normalize(u, dim=1).cpu().numpy())
            if r is not None:
                rec.append(((r - xb) ** 2).mean(dim=1).cpu().numpy())
    out = dict(en=np.concatenate(en) if en else np.zeros((0, 1), np.float32),
               de=np.concatenate(de) if de else np.zeros((0, 1), np.float32),
               rec=np.concatenate(rec) if rec else None)
    return out


def subset_emb(emb: dict, idx) -> dict:
    return dict(en=emb["en"][idx], de=emb["de"][idx],
                rec=None if emb["rec"] is None else emb["rec"][idx])


def concat_emb(a: dict, b: dict) -> dict:
    return dict(en=np.concatenate([a["en"], b["en"]]), de=np.concatenate([a["de"], b["de"]]),
                rec=None if a["rec"] is None else np.concatenate([a["rec"], b["rec"]]))


# ----------------------------------------------------------------------------------------------
# S2: decision heads
# ----------------------------------------------------------------------------------------------

def _compress(d: np.ndarray) -> np.ndarray:
    """Monotone tail compression: preserves ranking, stops extreme outliers dominating the fusion."""
    return np.sign(d) * np.log1p(np.abs(d))


class DensityHead:
    """Multi-prototype normal density in each latent branch + calibrated logistic fusion.
    Features (larger => more anomalous for the first two):
      [compress(med_en - logp_en(z)), compress(med_de - logp_de(u)), cos(z, mu_en), cos(u, mu_de), log rec]
    The Gaussian mixture is fit on trusted normals (seed + conformally accepted normals);
    the number of prototypes K is selected once by BIC; the logistic fusion is fit on a held-out
    labeled split the network never trains on, so it learns the class prior and the branch weighting.

    class_scores() (used only by the conformal triage when Config.score == 'density', never by the
    alarm): a second mixture per branch is fit on trusted attacks (seed attacks + accepted attacks);
      a_0(x) = mean over branches of the robust-standardised normal-density NLL
      a_1(x) = the same for the attack density.
    The attack density deliberately stays out of the logistic fusion: it would pull the alarm further
    toward the attack families already seen."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.k, self.gmm, self.mu, self.med = {}, {}, {}, {}
        self.nll_loc, self.nll_scale = {}, {}
        self.has_attack = False
        self.use_rec = False

    def _fit_nll_stats(self, key: str, Z: np.ndarray) -> None:
        """Median / IQR of the NLL on the data the mixture was fit on, so both branches (32-d and
        121/196-d) contribute on the same scale. A fixed monotone map per class: validity unaffected."""
        sub = Z[: min(len(Z), 20000)].astype(np.float64)
        nll = -self.gmm[key].score_samples(sub)
        q25, q50, q75 = np.percentile(nll, [25, 50, 75])
        self.nll_loc[key], self.nll_scale[key] = float(q50), float(max(q75 - q25, 1e-6))

    def _fit_gmm(self, b: str, Z: np.ndarray) -> None:
        rs = np.random.RandomState(self.seed)
        if len(Z) > self.cfg.gmm_max_fit:
            Z = Z[rs.choice(len(Z), self.cfg.gmm_max_fit, replace=False)]
        Z = Z.astype(np.float64)
        if b not in self.k:
            best = None
            for k in range(1, self.cfg.k_max + 1):
                if len(Z) < 10 * k:
                    break
                g = GaussianMixture(k, covariance_type="full", reg_covar=self.cfg.reg_covar,
                                    random_state=self.seed, max_iter=200).fit(Z)
                bic = g.bic(Z)
                if best is None or bic < best[0]:
                    best = (bic, k, g)
            self.k[b] = best[1]
            self.gmm[b] = best[2]
        else:
            g = GaussianMixture(self.k[b], covariance_type="full", reg_covar=self.cfg.reg_covar,
                                random_state=self.seed, max_iter=100,
                                means_init=self.gmm[b].means_).fit(Z)
            self.gmm[b] = g

    def fit(self, emb_normal: dict, emb_fus: dict, y_fus: np.ndarray,
            emb_attack: dict | None = None) -> "DensityHead":
        for b in ("en", "de"):
            Z = emb_normal[b]
            self._fit_gmm(b, Z)
            m = Z.mean(axis=0)
            self.mu[b] = m / (np.linalg.norm(m) + 1e-12)
            sub = Z[: min(len(Z), 20000)].astype(np.float64)
            self.med[b] = float(np.median(self.gmm[b].score_samples(sub)))
            self._fit_nll_stats(b, Z)
        self.has_attack = emb_attack is not None and len(emb_attack["en"]) >= 10
        if self.has_attack:
            for b in ("en", "de"):
                self._fit_gmm(b + "_att", emb_attack[b])
                self._fit_nll_stats(b + "_att", emb_attack[b])
        self.use_rec = emb_fus["rec"] is not None
        Fm = self.features(emb_fus)
        self.scaler = StandardScaler().fit(Fm)
        self.clf = LogisticRegression(C=1.0, max_iter=2000).fit(self.scaler.transform(Fm), y_fus)
        return self

    def features(self, emb: dict) -> np.ndarray:
        cols = []
        for b in ("en", "de"):
            ld = self.gmm[b].score_samples(emb[b].astype(np.float64))
            cols.append(_compress(self.med[b] - ld))
        for b in ("en", "de"):
            cols.append(emb[b].astype(np.float64) @ self.mu[b])
        if self.use_rec:
            cols.append(np.log(emb["rec"].astype(np.float64) + 1e-8))
        return np.stack(cols, axis=1)

    def decide(self, emb: dict):
        p = self.clf.predict_proba(self.scaler.transform(self.features(emb)))[:, 1]
        return (p >= 0.5).astype(np.int64), p

    def class_scores(self, emb: dict) -> np.ndarray:
        """(n, 2) per-class nonconformity: column 0 from the normal density, column 1 from the attack
        density (larger = conforms less to that class)."""
        if not self.has_attack:
            raise RuntimeError("class_scores needs an attack density: pass emb_attack to fit()")
        cols = []
        for suffix in ("", "_att"):
            z = [(-self.gmm[b + suffix].score_samples(emb[b].astype(np.float64)) - self.nll_loc[b + suffix])
                 / self.nll_scale[b + suffix] for b in ("en", "de")]
            cols.append(np.mean(z, axis=0))
        return np.stack(cols, axis=1)


def _gauss_pdf(x, mu, sigma):
    sigma = max(abs(float(sigma)), 1e-6)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


class Gauss2Head:
    """Faithful AOC-IDS decision: per branch, cosine to the seed-normal mean, equal-weight two-Gaussian
    MLE (Nelder-Mead) over the training pool, and a vote by |pdf_a - pdf_n| (kept for comparison)."""

    def fit(self, emb_seed_normal: dict, emb_pool: dict, y_pool: np.ndarray) -> "Gauss2Head":
        self.mu, self.params = {}, {}
        for b in ("en", "de"):
            mu = emb_seed_normal[b].mean(axis=0)
            self.mu[b] = mu / (np.linalg.norm(mu) + 1e-12)
            s = emb_pool[b] @ self.mu[b]
            sn, sa = s[y_pool == 0], s[y_pool == 1]
            if len(sa) < 2:
                sa = np.array([s.min(), s.min() + 1e-3])
            x0 = np.array([sn.mean(), sn.std(), sa.mean(), sa.std()])

            def nll(p, data=s):
                return -np.sum(np.log(0.5 * _gauss_pdf(data, p[0], p[1])
                                      + 0.5 * _gauss_pdf(data, p[2], p[3]) + 1e-300))

            m1, s1, m2, s2 = sopt.minimize(nll, x0, method="Nelder-Mead").x
            self.params[b] = (m1, s1, m2, s2) if m1 > m2 else (m2, s2, m1, s1)
        return self

    def decide(self, emb: dict):
        out = {}
        for b in ("en", "de"):
            s = emb[b] @ self.mu[b]
            mn, sn, ma, sa = self.params[b]
            pn, pa = _gauss_pdf(s, mn, sn), _gauss_pdf(s, ma, sa)
            out[b] = ((pa > pn).astype(np.int64), np.abs(pa - pn), pa / (pa + pn + 1e-300))
        use_en = out["en"][1] > out["de"][1]
        pred = np.where(use_en, out["en"][0], out["de"][0])
        p = np.where(use_en, out["en"][2], out["de"][2])
        return pred, p


# ----------------------------------------------------------------------------------------------
# S3: drift monitor (C2ST + density ratio)
# ----------------------------------------------------------------------------------------------

class DriftMonitor:
    """Classifier two-sample test between a reference set and a target set, both embedded with the
    CURRENT model (so the statistic measures the data, not our own update).
    auc():   out-of-fold ROC-AUC (0.5 = no detectable shift) = the drift statistic D_t.
    ratio(): density-ratio weights w(x) = p(tgt|x)/p(ref|x) * n_ref/n_tgt for weighted conformal."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rs = np.random.RandomState(seed)

    def _sub(self, Z):
        if len(Z) > self.cfg.drift_max:
            return Z[self.rs.choice(len(Z), self.cfg.drift_max, replace=False)]
        return Z

    def auc(self, ref: np.ndarray, tgt: np.ndarray) -> float:
        ref, tgt = self._sub(ref), self._sub(tgt)
        if len(ref) < 10 or len(tgt) < 10:
            return float("nan")
        X = np.vstack([ref, tgt]).astype(np.float64)
        y = np.r_[np.zeros(len(ref)), np.ones(len(tgt))]
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(X, y):
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, oof))

    def ratio(self, ref: np.ndarray, tgt: np.ndarray, query: np.ndarray | None = None):
        """Fit ref vs tgt, return (w(ref), w(query)); query defaults to tgt.
        tgt must be a sample of the CURRENT target distribution (the newest chunk). Fitting it on the
        whole re-labeled pool instead makes the target look like the old stream, so the weights stay
        ~1 and weighted conformal never reacts to drift (the bug seen in the first P2 runs).
        query is what gets weighted: with re-labeling, every pool sample being re-triaged."""
        tgt_fit = self._sub(tgt)
        X = np.vstack([ref, tgt_fit]).astype(np.float64)
        y = np.r_[np.zeros(len(ref)), np.ones(len(tgt_fit))]
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
        k = len(ref) / len(tgt_fit)

        def w(Z):
            p = clf.predict_proba(Z.astype(np.float64))[:, 1]
            r = p / np.clip(1 - p, 1e-12, None) * k
            return np.clip(r, 1.0 / self.cfg.w_clip, self.cfg.w_clip)

        return w(ref), w(tgt if query is None else query)


# ----------------------------------------------------------------------------------------------
# S4: Mondrian weighted-conformal possibilistic triage
# ----------------------------------------------------------------------------------------------

ACCEPT, QUARANTINE, REVIEW = 0, 1, 2


def posterior_scores(p_attack: np.ndarray) -> np.ndarray:
    """Per-class nonconformity from a binary posterior: column c = -log p(c|x)."""
    p = np.clip(np.asarray(p_attack, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.stack([-np.log(1 - p), -np.log(p)], axis=1)


def _as_scores(s: np.ndarray) -> np.ndarray:
    """A 1-D array is a posterior p(attack|x); a 2-D (n, 2) array is already per-class scores."""
    s = np.asarray(s, dtype=np.float64)
    return posterior_scores(s) if s.ndim == 1 else s


class ConformalTriage:
    """Class-conditional (Mondrian) conformal triage on per-class nonconformity scores a_c(x).
    Two kinds of score are supported (Config.score):
      posterior: a_c(x) = -log p(c|x) from the fused posterior. One number decides both classes, so
                 'neither class' and 'both classes' are just the middle band of that number.
      density:   a_0(x) from the normal-class density, a_1(x) from the attack-class density
                 (DensityHead.class_scores). Each class is calibrated on its own score, so the p-values
                 stay valid, and an empty set now means far from BOTH classes, i.e. novel.
    P-values on a held-out calibration split, optionally weighted for covariate shift:
        pi_x(c) = [ sum_{i: y_i=c} w_i 1(a_i >= a_c(x)) + w(x) ] / [ sum_{i: y_i=c} w_i + w(x) ].
    pi_x(c) is the possibility (membership) of label c. Gamma(x) = {c : pi_x(c) > eps}.
      |Gamma| = 1 -> ACCEPT with that label   (P[true label excluded | y=c] <= eps per class)
      Gamma = {0,1} -> QUARANTINE (ambiguous; re-examined every round under re-labeling)
      Gamma = {}    -> REVIEW (conforms to neither class: novel; sent to the analyst queue + IG)
    If the effective calibration size of a class is below 1/eps - 1, that class cannot be excluded
    at level eps, so its p-value is set to 1 (no acceptance against it): certification failure."""

    def __init__(self, eps: float):
        self.eps = eps

    def calibrate(self, s_cal: np.ndarray, y_cal: np.ndarray) -> "ConformalTriage":
        """s_cal: posterior p(attack|x) (n,) or per-class scores (n, 2). Each calibration point keeps
        only the score of its own class."""
        A = _as_scores(s_cal)
        self.y_cal = y_cal
        self.a_cal = A[np.arange(len(y_cal)), y_cal]
        return self

    def _pval(self, a_test, a_cal, w_cal, w_test):
        order = np.argsort(a_cal)
        a_s, w_s = a_cal[order], w_cal[order]
        tail = np.r_[np.cumsum(w_s[::-1])[::-1], 0.0]  # tail[j] = sum_{i>=j} w_s[i]
        j = np.searchsorted(a_s, a_test, side="left")   # first index with a_s >= a_test
        return (tail[j] + w_test) / (w_s.sum() + w_test)

    def pvalues(self, s_test: np.ndarray, w_test=None, w_cal=None):
        """s_test: same kind as passed to calibrate (posterior (n,) or per-class scores (n, 2))."""
        A = _as_scores(s_test)
        n = len(A)
        w_test = np.ones(n) if w_test is None else w_test
        w_cal = np.ones(len(self.a_cal)) if w_cal is None else w_cal
        pv = []
        for c in (0, 1):
            m = self.y_cal == c
            wc = w_cal[m]
            ess = wc.sum() ** 2 / max((wc ** 2).sum(), 1e-12)
            a_test = A[:, c]
            if ess < 1.0 / self.eps - 1.0:
                pv.append(np.ones(n))
            else:
                pv.append(self._pval(a_test, self.a_cal[m], wc, w_test))
        return pv[0], pv[1]

    def decide(self, p0: np.ndarray, p1: np.ndarray):
        in0, in1 = p0 > self.eps, p1 > self.eps
        status = np.full(len(p0), QUARANTINE, dtype=np.int64)
        status[in0 ^ in1] = ACCEPT
        status[~in0 & ~in1] = REVIEW
        label = np.where(in1 & ~in0, 1, 0).astype(np.int64)
        p_other = np.where(label == 1, p0, p1)
        weight = np.clip(1.0 - p_other / self.eps, 0.0, 1.0)  # conformal margin in (0, 1]
        weight[status != ACCEPT] = 0.0
        return status, label, weight

    def admission(self, p0: np.ndarray, p1: np.ndarray, admit_review: bool):
        """What enters training: (admit mask, label, weight).
        Always: ACCEPT samples with their single label and margin weight (decide()).
        admit_review: REVIEW samples too, labeled attack. They have pi(normal) <= eps, so a normal sample
        is admitted as attack with probability <= eps: the per-class guarantee still holds. Weight is
        the margin against normal, 1 - pi(normal)/eps. Without this, novel attacks (which land in REVIEW)
        never reach training and the online loop cannot learn them."""
        status, label, weight = self.decide(p0, p1)
        admit = status == ACCEPT
        if admit_review:
            rv = status == REVIEW
            admit = admit | rv
            label = np.where(rv, 1, label)
            weight = np.where(rv, np.clip(1.0 - p0 / self.eps, 0.0, 1.0), weight)
        return status, admit, label, weight


# ----------------------------------------------------------------------------------------------
# S6: differentiable replica of the fused score + Integrated Gradients (off the learning path)
# ----------------------------------------------------------------------------------------------

def gmm_logpdf_np(Z: np.ndarray, g: GaussianMixture) -> np.ndarray:
    """Reference numpy implementation of sklearn's full-covariance score_samples (used in tests)."""
    d = Z.shape[1]
    out = []
    for k in range(g.n_components):
        P = g.precisions_cholesky_[k]
        y = (Z - g.means_[k]) @ P
        out.append(-0.5 * (d * np.log(2 * np.pi) + (y ** 2).sum(1)) + np.log(np.diag(P)).sum()
                   + np.log(g.weights_[k]))
    out = np.stack(out, 1)
    m = out.max(1, keepdims=True)
    return (m + np.log(np.exp(out - m).sum(1, keepdims=True)))[:, 0]


if torch is not None:

    class FusedScorer(nn.Module):
        """logit p(attack | x) of the DensityHead, written in torch so gradients reach the input."""

        def __init__(self, model, head: DensityHead, device):
            super().__init__()
            self.model = model
            self.use_rec = head.use_rec
            t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
            self.g = {}
            for b in ("en", "de"):
                g = head.gmm[b]
                P = g.precisions_cholesky_
                self.g[b] = dict(logw=t(np.log(g.weights_)), means=t(g.means_), P=t(P),
                                 logdet=t(np.log(np.diagonal(P, axis1=1, axis2=2)).sum(1)),
                                 med=float(head.med[b]), mu=t(head.mu[b]))
            self.sc_mean = t(head.scaler.mean_)
            self.sc_scale = t(head.scaler.scale_)
            self.coef = t(head.clf.coef_[0])
            self.intercept = float(head.clf.intercept_[0])

        def _ld(self, Z, b):
            g = self.g[b]
            diff = Z[:, None, :] - g["means"][None]
            y = torch.einsum("nkd,kde->nke", diff, g["P"])
            d = Z.shape[1]
            lp = -0.5 * (d * math.log(2 * math.pi) + (y ** 2).sum(-1)) + g["logdet"][None] + g["logw"][None]
            return torch.logsumexp(lp, dim=1)

        def forward(self, x):
            z, u, r = self.model(x)
            zn, un = F.normalize(z, dim=1), F.normalize(u, dim=1)
            feats = []
            for b, Z in (("en", zn), ("de", un)):
                dd = self.g[b]["med"] - self._ld(Z, b)
                feats.append(torch.sign(dd) * torch.log1p(torch.abs(dd)))
            feats.append(zn @ self.g["en"]["mu"])
            feats.append(un @ self.g["de"]["mu"])
            if self.use_rec:
                feats.append(torch.log(((r - x) ** 2).mean(dim=1) + 1e-8))
            Fm = torch.stack(feats, dim=1)
            return ((Fm - self.sc_mean) / self.sc_scale) @ self.coef + self.intercept

    def integrated_gradients(f, x, base, steps: int):
        """Midpoint-rule IG. Returns attributions (n, d) and the completeness gap
        |sum_i attr_i - (f(x) - f(base))| / |f(x) - f(base)| (IG's completeness axiom as fidelity)."""
        total = torch.zeros_like(x)
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (base[None] + a * (x - base[None])).detach().requires_grad_(True)
            g, = torch.autograd.grad(f(xi).sum(), xi)
            total += g
        attr = (x - base[None]) * total / steps
        with torch.no_grad():
            delta = f(x) - f(base[None])
            gap = (attr.sum(1) - delta).abs() / (delta.abs() + 1e-8)
        return attr.detach().cpu().numpy(), gap.cpu().numpy()


def feature_groups(cols, dataset):
    """Aggregate one-hot columns back to their original feature (IG on one-hot is otherwise fragmented)."""
    groups = {}
    for i, c in enumerate(cols):
        key = c
        for p in ONEHOT_PREFIXES[dataset]:
            if c.startswith(p):
                key = p.rstrip("_")
                break
        groups.setdefault(key, []).append(i)
    return groups


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------

def ece_score(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def detection_metrics(y, pred, p, fam=None, s_normal=None) -> dict:
    """Threshold metrics of the alarm (pred) plus threshold-free ranking quality:
    auroc/auprc of the fused posterior p, and of the normal-class nonconformity s_normal if given
    (the one-class score), so representation quality is separated from where the threshold sits."""
    out = dict(acc=accuracy_score(y, pred), pre=precision_score(y, pred, zero_division=0),
               rec=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
               macro_f1=f1_score(y, pred, average="macro", zero_division=0), ece=ece_score(p, y),
               fpr=float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), n=int(len(y)))
    if len(np.unique(y)) == 2:
        out["auroc"], out["auprc"] = roc_auc_score(y, p), average_precision_score(y, p)
        if s_normal is not None:
            out["auroc_normal_score"] = roc_auc_score(y, s_normal)
            out["auprc_normal_score"] = average_precision_score(y, s_normal)
    if fam is not None:
        for f in sorted(set(fam)):
            if f in ("normal", "attack"):
                continue
            m = fam == f
            out[f"recall_{f}"] = float((pred[m] == 1).mean())
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------
# One run (one seed)
# ----------------------------------------------------------------------------------------------

def run_seed(cfg: Config, D: dict, seed: int, device, out: Path) -> dict:
    setup_seed(seed)
    rng = np.random.default_rng(seed)
    ytr, yte = D["ytr"], D["yte"]
    N = len(ytr)

    # protocol split, identical to the baseline (train_test_split on indices with the same seed)
    seed_idx, stream_idx = train_test_split(np.arange(N), test_size=cfg.stream_frac, random_state=seed)

    # S0 preprocessing
    pre = FrozenPreprocessor(cfg.preproc)
    if cfg.preproc == "perfile":
        Xtr, Xte = pre.transform(D["Xtr"]), pre.transform(D["Xte"])
    else:
        pre.fit(D["Xtr"][seed_idx])
        Xtr, Xte = pre.transform(D["Xtr"]), pre.transform(D["Xte"])

    holdout = cfg.head == "density" or cfg.gate == "conformal"
    if holdout:
        lab_idx, hold_idx = train_test_split(seed_idx, test_size=cfg.holdout_frac,
                                             stratify=ytr[seed_idx], random_state=seed)
        fus_idx, cal_idx = train_test_split(hold_idx, test_size=0.5, stratify=ytr[hold_idx],
                                            random_state=seed)
    else:
        lab_idx, fus_idx, cal_idx = seed_idx, np.array([], int), np.array([], int)

    if cfg.protocol == "p1":
        sX, sy, sfam = Xtr[stream_idx], ytr[stream_idx], D["ftr"][stream_idx]
        s_is_test = np.zeros(len(sy), bool)
    else:
        perm = rng.permutation(len(yte))
        sX = np.vstack([Xtr[stream_idx], Xte[perm]])
        sy = np.r_[ytr[stream_idx], yte[perm]]
        sfam = np.r_[D["ftr"][stream_idx], D["fte"][perm]]
        s_is_test = np.r_[np.zeros(len(stream_idx), bool), np.ones(len(perm), bool)]
    M = len(sy)

    X_lab_t = torch.as_tensor(Xtr[lab_idx], device=device)
    X_str_t = torch.as_tensor(sX, device=device)
    y_lab = ytr[lab_idx]

    # S1 initial training on the labeled seed
    d = Xtr.shape[1]
    model = AOCNet(d, cfg.recon).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    crc = WeightedCRC(cfg.tau, faithful=cfg.faithful_crc)
    t_train = time.time()
    print(f"  initial training on the labeled seed: {len(y_lab)} samples, {cfg.epoch0} epochs", flush=True)
    train_epochs(model, opt, crc, X_lab_t, y_lab, np.ones(len(y_lab)), cfg.epoch0, cfg, rng,
                 label="initial training")
    time_train = time.time() - t_train
    time_trust = 0.0

    head = DensityHead(cfg, seed) if cfg.head == "density" else Gauss2Head()
    triage = ConformalTriage(cfg.eps) if holdout else None
    monitor = DriftMonitor(cfg, seed)

    # stream state
    det_pred = np.full(M, -1, np.int64)
    det_p = np.full(M, np.nan)
    acc_mask = np.zeros(M, bool)
    train_lab = np.zeros(M, np.int64)
    acc_w = np.zeros(M)
    status_at_arrival = np.full(M, -1, np.int64)
    det_S = np.full((M, 2), np.nan)   # per-class nonconformity at arrival (for P2 triage reporting)
    state = dict(cal_en=None)

    def scores(emb: dict) -> np.ndarray:
        """Conformal nonconformity input: per-class density scores (n, 2) or the posterior (n,)."""
        return head.class_scores(emb) if cfg.score == "density" else head.decide(emb)[1]

    def alarm(pred: np.ndarray, S: np.ndarray) -> np.ndarray:
        """Alarm rule. posterior: fused posterior >= 0.5 (pred as given).
        conformal: posterior OR normal class excluded (pi(normal) <= eps).
        oneclass:  normal class excluded only. pi(normal) is computed against held-out normals, so the
                   false-alarm rate is <= eps under exchangeability, and the supervised fusion (whose
                   threshold is set by DoS/Probe) is out of the alarm."""
        if cfg.alarm == "posterior" or triage is None:
            return pred
        p0, _ = triage.pvalues(S)
        excluded = p0 <= cfg.eps
        return np.where(excluded, 1, pred) if cfg.alarm == "conformal" else excluded.astype(np.int64)

    def refit(seen: int) -> None:
        emb_lab = embed(model, X_lab_t, device)
        if cfg.head == "density":
            nrm = subset_emb(emb_lab, y_lab == 0)
            # normal_fit == "seed": never widen the normal density with self-labeled samples, so attacks
            # wrongly accepted as normal cannot pull it toward themselves (feedback loop under drift)
            sel = np.flatnonzero(acc_mask[:seen] & (train_lab[:seen] == 0)) if cfg.normal_fit == "accepted"                 else np.array([], dtype=np.int64)
            if len(sel):
                nrm = concat_emb(nrm, embed(model, X_str_t[torch.as_tensor(sel, device=device)], device))
            att = None
            if cfg.score == "density":  # trusted attacks = seed attacks + currently accepted attacks
                att = subset_emb(emb_lab, y_lab == 1)
                sel_a = np.flatnonzero(acc_mask[:seen] & (train_lab[:seen] == 1))
                if len(sel_a):
                    att = concat_emb(att, embed(model, X_str_t[torch.as_tensor(sel_a, device=device)], device))
            emb_fus = embed(model, Xtr[fus_idx], device)
            head.fit(nrm, emb_fus, ytr[fus_idx], emb_attack=att)
        else:
            emb_pool, y_pool = emb_lab, y_lab
            if seen:
                emb_pool = concat_emb(emb_lab, embed(model, X_str_t[:seen], device))
                y_pool = np.r_[y_lab, det_pred[:seen]]
            head.fit(subset_emb(emb_lab, y_lab == 0), emb_pool, y_pool)
        if triage is not None:
            emb_cal = embed(model, Xtr[cal_idx], device)
            triage.calibrate(scores(emb_cal), ytr[cal_idx])
            state["cal_en"] = emb_cal["en"]

    t0 = time.time()
    refit(0)
    time_trust += time.time() - t0

    chunks = [(a, min(a + cfg.interval, M)) for a in range(0, M, cfg.interval)]
    if cfg.max_chunks:
        chunks = chunks[:cfg.max_chunks]
    log_rows = []

    for t, (a, b) in enumerate(chunks):
        t_tr0 = time.time()
        # 1) prequential detection on the new chunk (before any update on it)
        idx_c = torch.arange(a, b, device=device)
        emb_c = embed(model, X_str_t[idx_c], device)
        pred_c, p_c = head.decide(emb_c)
        if triage is not None:
            det_S[a:b] = _as_scores(scores(emb_c))
            pred_c = alarm(pred_c, det_S[a:b])
        det_pred[a:b], det_p[a:b] = pred_c, p_c
        row = dict(chunk=t, start=a, end=b, test_part=bool(s_is_test[a:b].any()),
                   chunk_acc=float((pred_c == sy[a:b]).mean()))

        # 2) admission
        if cfg.gate in ("all", "flip"):
            lab = pred_c.copy()
            if cfg.gate == "flip":
                k = int(cfg.flip * len(lab))
                fi = np.random.choice(len(lab), k, replace=False)
                lab[fi] = 1 - lab[fi]
            train_lab[a:b], acc_mask[a:b], acc_w[a:b] = lab, True, 1.0
        else:
            row["drift_auc_chunk"] = monitor.auc(state["cal_en"], emb_c["en"])
            if cfg.relabel:
                q_lo = 0
                emb_q = embed(model, X_str_t[:b], device)
            else:
                q_lo, emb_q = a, emb_c
            s_q = scores(emb_q)
            w_cal = w_q = None
            if cfg.weighted:
                # target distribution = the newest chunk; weights are applied to every re-triaged sample
                w_cal, w_q = monitor.ratio(state["cal_en"], emb_c["en"], query=emb_q["en"])
                row["w_cal_ess"] = float(w_cal.sum() ** 2 / (w_cal ** 2).sum())
                row["w_chunk_mean"] = float(w_q[a - q_lo:].mean())
            p0, p1 = triage.pvalues(s_q, w_q, w_cal)
            st, adm, lab, wt = triage.admission(p0, p1, cfg.admit_review)
            acc_mask[q_lo:b] = adm
            train_lab[q_lo:b] = lab
            acc_w[q_lo:b] = wt
            st_c = st[a - q_lo:]
            status_at_arrival[a:b] = st_c
            row.update(chunk_accept=float((st_c == ACCEPT).mean()),
                       chunk_quarantine=float((st_c == QUARANTINE).mean()),
                       chunk_review=float((st_c == REVIEW).mean()))

        # admission audit against the hidden stream labels (never used for learning)
        sel = np.flatnonzero(acc_mask[:b])
        wrong = train_lab[sel] != sy[sel]
        row.update(pool_coverage=float(len(sel) / b),
                   accepted_precision=float(1 - wrong.mean()) if len(sel) else float("nan"),
                   wrong_labels_in_pool=int(wrong.sum()))
        for c in (0, 1):
            nc = max(int((sy[:b] == c).sum()), 1)
            row[f"admitted_error_class{c}"] = float(((sy[sel] == c) & wrong).sum() / nc)

        # 3) controlled update
        ttr = time.time()
        Xt = torch.cat([X_lab_t, X_str_t[torch.as_tensor(sel, device=device, dtype=torch.long)]])
        yt = np.r_[y_lab, train_lab[sel]]
        wt_all = np.r_[np.ones(len(y_lab)), acc_w[sel]]
        train_epochs(model, opt, crc, Xt, yt, wt_all, cfg.epoch1, cfg, rng)
        dt_train = time.time() - ttr
        time_train += dt_train

        # 4) refit decision head + recalibrate on the untouched calibration split
        refit(b)
        time_trust += (time.time() - t_tr0) - dt_train
        row["seconds"] = time.time() - t_tr0
        log_rows.append(row)
        print(f"  [seed {seed}] chunk {t + 1}/{len(chunks)} acc={row['chunk_acc']:.4f} "
              f"pool_prec={row['accepted_precision']:.4f} cov={row['pool_coverage']:.3f}", flush=True)

    pd.DataFrame(log_rows).to_csv(out / f"chunks_seed{seed}.csv", index=False)

    # final evaluation
    res = dict(seed=seed, time_train_s=time_train, time_trust_s=time_trust,
               trust_overhead=time_trust / max(time_train, 1e-9))
    if cfg.head == "density":
        res["k_prototypes"] = {b: int(head.k[b]) for b in ("en", "de")}
    last = log_rows[-1] if log_rows else {}
    res.update({f"final_{k}": last[k] for k in ("accepted_precision", "pool_coverage",
                                                  "wrong_labels_in_pool", "admitted_error_class0",
                                                  "admitted_error_class1") if k in last})

    if cfg.protocol == "p1":
        emb_te = embed(model, Xte, device)
        pred, p = head.decide(emb_te)
        eval_S = _as_scores(scores(emb_te)) if triage is not None else None
        if triage is not None:
            pred = alarm(pred, eval_S)
        res["test"] = detection_metrics(yte, pred, p, D["fte"] if cfg.dataset == "nsl" else None,
                                        s_normal=eval_S[:, 0] if cfg.score == "density" else None)
        eval_X, eval_y, eval_p, eval_fam = Xte, yte, p, D["fte"]
        eval_status = None
    else:
        m = s_is_test & (det_pred >= 0)
        if m.any():
            res["test_prequential"] = detection_metrics(sy[m], det_pred[m], det_p[m],
                                                        sfam[m] if cfg.dataset == "nsl" else None,
                                                        s_normal=det_S[m, 0] if cfg.score == "density" else None)
        else:  # e.g. a --max_chunks smoke test that never reaches the test part of the stream
            print("  (P2: no test-part chunk was processed; prequential metrics skipped)")
        eval_X, eval_y, eval_p, eval_fam = sX[m], sy[m], det_p[m], sfam[m]
        eval_S = det_S[m]
        # what the gate actually decided when each sample arrived (weighted, current model at the time)
        eval_status = status_at_arrival[m] if (status_at_arrival[m] >= 0).all() else None

    # triage on the evaluation set: is the REVIEW queue enriched for attacks / zero-days?
    if triage is not None and len(eval_y):
        if eval_status is not None:
            st = eval_status
        else:
            e0, e1 = triage.pvalues(eval_S)
            st, _, _ = triage.decide(e0, e1)
        rv = st == REVIEW
        res["eval_triage"] = dict(accept=float((st == ACCEPT).mean()),
                                  quarantine=float((st == QUARANTINE).mean()),
                                  review=float(rv.mean()),
                                  attack_rate_overall=float(eval_y.mean()),
                                  attack_rate_in_review=float(eval_y[rv].mean()) if rv.any() else float("nan"))
        if cfg.dataset == "nsl" and rv.any():  # which families land in REVIEW (novelty check, H6)
            fams, cnt = np.unique(eval_fam[rv], return_counts=True)
            res["eval_triage"]["review_family_share"] = {str(f): float(c / rv.sum()) for f, c in zip(fams, cnt)}
            res["eval_triage"]["review_rate_by_family"] = {
                str(f): float(rv[eval_fam == f].mean()) for f in np.unique(eval_fam)}

        # S6: Integrated Gradients for REVIEW samples (analyst report, off the learning path)
        if cfg.xai and cfg.head == "density" and (st == REVIEW).any():
            ridx = np.flatnonzero(st == REVIEW)[: cfg.ig_max]
            scorer = FusedScorer(model, head, device).eval()
            base = torch.as_tensor(Xtr[lab_idx][y_lab == 0].mean(axis=0), device=device)
            xr = torch.as_tensor(eval_X[ridx], device=device)
            attr, gap = integrated_gradients(scorer, xr, base, cfg.ig_steps)
            groups = feature_groups(D["cols"], cfg.dataset)
            names = list(groups)
            G = np.stack([attr[:, groups[g]].sum(1) for g in names], 1)
            rows = []
            for i, r in enumerate(ridx):
                top = np.argsort(-G[i])[:5]
                rows.append(dict(eval_index=int(r), true_label=int(eval_y[r]),
                                 p_attack=float(eval_p[r]), completeness_gap=float(gap[i]),
                                 **{f"top{j + 1}": f"{names[k]}:{G[i, k]:+.4f}"
                                    for j, k in enumerate(top)}))
            pd.DataFrame(rows).to_csv(out / f"review_ig_seed{seed}.csv", index=False)
            res["ig_completeness_gap_median"] = float(np.median(gap))
    return res


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------

def build_config(argv=None) -> Config:
    ap = argparse.ArgumentParser(description="TG-AOC: Trust-Gated AOC-IDS")
    ap.add_argument("--dataset", choices=["nsl", "unsw"], default="nsl")
    ap.add_argument("--data_root", default=".")
    ap.add_argument("--protocol", choices=["p1", "p2"], default="p1")
    ap.add_argument("--preset", choices=list(PRESETS), default="tgaoc")
    ap.add_argument("--preproc", choices=["seed_log", "perfile"])
    ap.add_argument("--head", choices=["density", "gauss2"])
    ap.add_argument("--gate", choices=["conformal", "all", "flip"])
    ap.add_argument("--alarm", choices=["posterior", "conformal", "oneclass"],
                    help="posterior: fused posterior >= 0.5 | conformal: posterior OR normal class excluded | "
                         "oneclass: normal class excluded only (threshold from held-out normals, no fusion)")
    ap.add_argument("--admit_review", action="store_true", help="train on REVIEW samples as attacks")
    ap.add_argument("--no_admit_review", action="store_true")
    ap.add_argument("--normal_fit", choices=["accepted", "seed"],
                    help="fit the normal density on seed + accepted normals (default) or on seed normals only")
    ap.add_argument("--score", choices=["density", "posterior"],
                    help="conformal nonconformity: per-class densities (needs --head density) or the posterior")
    ap.add_argument("--no_relabel", action="store_true")
    ap.add_argument("--no_recon", action="store_true")
    ap.add_argument("--no_weighted", action="store_true")
    ap.add_argument("--no_balanced", action="store_true")
    ap.add_argument("--faithful_crc", action="store_true")
    # positive switches, so an ablation ladder can start from --preset baseline and add one thing at a time
    ap.add_argument("--relabel", action="store_true")
    ap.add_argument("--recon", action="store_true")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--fixed_crc", action="store_true", help="exclude the CRC diagonal as in paper Eq. (2)")
    ap.add_argument("--epoch0", type=int)
    ap.add_argument("--epoch1", type=int)
    ap.add_argument("--interval", type=int)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=5009)
    ap.add_argument("--max_chunks", type=int, default=0)
    ap.add_argument("--no_xai", action="store_true")
    ap.add_argument("--out_dir", default="tgaoc_runs")
    ap.add_argument("--tag", default="", help="output sub-folder name (default: derived from the switches)")
    ap.add_argument("--resume", action="store_true",
                    help="keep seeds already in <out_dir>/<tag>/results.json and run only the missing ones")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    cfg = Config(dataset=a.dataset, data_root=a.data_root, protocol=a.protocol, preset=a.preset,
                 seeds=a.seeds, seed0=a.seed0, max_chunks=a.max_chunks, xai=not a.no_xai,
                 out_dir=a.out_dir, tag=a.tag, resume=a.resume, device=a.device)
    for k, v in DATASET_DEFAULTS[a.dataset].items():
        setattr(cfg, k, v)
    for k, v in PRESETS[a.preset].items():
        setattr(cfg, k, v)
    for k in ("preproc", "head", "gate", "alarm", "score", "normal_fit", "epoch0", "epoch1", "interval"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    for k in ("relabel", "recon", "weighted", "balanced"):
        if getattr(a, k):
            setattr(cfg, k, True)
    if a.fixed_crc:
        cfg.faithful_crc = False
    if a.no_relabel:
        cfg.relabel = False
    if a.no_recon:
        cfg.recon = False
    if a.no_weighted:
        cfg.weighted = False
    if a.no_balanced:
        cfg.balanced = False
    if a.admit_review:
        cfg.admit_review = True
    if a.no_admit_review:
        cfg.admit_review = False
    if a.faithful_crc:
        cfg.faithful_crc = True
    if cfg.gate != "conformal":
        cfg.relabel = False
        cfg.weighted = False
        cfg.admit_review = False
    if cfg.score == "density" and cfg.head != "density":
        if a.score == "density":
            raise SystemExit("--score density needs --head density (the class densities live in that head)")
        cfg.score = "posterior"
    if cfg.alarm == "oneclass" and cfg.score != "density":
        if a.alarm == "oneclass":
            raise SystemExit("--alarm oneclass needs --score density (it thresholds the normal-density score)")
        cfg.alarm = "conformal"  # preset default without a density head: posterior OR normal excluded
    return cfg


def summarize(results: list, key: str) -> dict:
    rows = [r[key] for r in results if key in r]
    if not rows:
        return {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
            for k in keys}


def run_tag(cfg: Config) -> str:
    """Output folder name. Encodes every architecture switch, so the runs of an ablation ladder
    (which differ by one flag at a time) never overwrite each other."""
    if cfg.tag:
        return cfg.tag
    tag = f"{cfg.dataset}_{cfg.protocol}_{cfg.preset}_{cfg.preproc}_{cfg.head}_{cfg.gate}"
    flags = [name for name, on in (("relabel", cfg.relabel), ("recon", cfg.recon),
                                   ("balanced", cfg.balanced), ("weighted", cfg.weighted),
                                   ("crcfix", not cfg.faithful_crc), ("admitreview", cfg.admit_review)) if on]
    if flags:
        tag += "_" + "-".join(flags)
    if cfg.alarm != "posterior":
        tag += f"_alarm-{cfg.alarm}"
    if cfg.score != "posterior" and (cfg.gate == "conformal" or cfg.alarm != "posterior"):
        tag += f"_score-{cfg.score}"
    if cfg.normal_fit != "accepted" and cfg.head == "density":
        tag += f"_normalfit-{cfg.normal_fit}"
    dflt = DATASET_DEFAULTS[cfg.dataset]
    if (cfg.epoch0, cfg.epoch1, cfg.interval) != (dflt["epoch0"], dflt["epoch1"], dflt["interval"]):
        tag += f"_e{cfg.epoch0}-{cfg.epoch1}-i{cfg.interval}"
    return tag


def main(argv=None) -> Path:
    if torch is None:
        raise SystemExit("PyTorch is required to run TG-AOC (pip install torch).")
    cfg = build_config(argv)
    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if cfg.device == "auto" else cfg.device))
    tag = run_tag(cfg)
    out = Path(cfg.out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"TG-AOC | {tag} | device={device}")
    D = load_dataset(cfg.dataset, cfg.data_root)

    results = []
    wanted = [cfg.seed0 + i for i in range(cfg.seeds)]
    res_path = out / "results.json"
    if cfg.resume and res_path.exists():
        results = [r for r in json.loads(res_path.read_text()) if r.get("seed") in wanted]
    done = {r["seed"] for r in results}
    for seed in wanted:
        if seed in done:
            print(f"seed {seed}: already in {res_path}, skipped (--resume)")
            continue
        print(f"seed {seed}")
        r = run_seed(cfg, D, seed, device, out)
        results.append(r)
        results.sort(key=lambda x: x["seed"])
        res_path.write_text(json.dumps(results, indent=2))
        key = "test" if cfg.protocol == "p1" else "test_prequential"
        if key not in r:
            continue
        m = r[key]
        print(f"  -> acc={m['acc']:.4f} pre={m['pre']:.4f} rec={m['rec']:.4f} f1={m['f1']:.4f} "
              f"ece={m['ece']:.4f} | pool precision={r.get('final_accepted_precision', float('nan')):.4f} "
              f"| trust overhead={r['trust_overhead']:.2f}x of training time")

    key = "test" if cfg.protocol == "p1" else "test_prequential"
    summary = summarize(results, key)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nmean +/- sd over seeds")
    for k, (mu, sd) in summary.items():
        print(f"  {k:>16s}: {mu:.4f} +/- {sd:.4f}")
    return out


if __name__ == "__main__":
    main()
