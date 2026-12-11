"""Nested threshold protocol (Supplement R).

* Outer 5-fold StratifiedGroupKFold grouped by question (``random_state = seed``).
* The abort threshold tau is chosen on inner grouped out-of-fold predictions of the training folds only
  (4 inner folds, ``random_state = seed + 100``) and then applied once to the held-out fold.
  Threshold rules without fitted parameters (entropy rule, any-step rule) choose tau on the training chains.
* AA uses the tau that maximizes inner AA; TCAA uses the tau that maximizes inner TCAA.
* Results are the mean over seeds of the mean over the 5 outer folds.
* Chains with at most MIN_STEP steps are dropped. No feature uses the realized chain length T except the
  "main" variant (8 features incl. s/T), which is the main-table feature set evaluated with the
  main-table threshold rule (tau tuned on each validation fold).

Variants (feature columns in :data:`d2d.features.NESTED_COLS`):
  main  8 features (true-T s/T), tau tuned on the scored fold   [main-table protocol]
  d2d   7 features: v, c, e, H, s, dH, sigma2_H                 [D2D-LogReg]
  inv   6 features: no s, no s/T, length-decile weights          [D2D-Inv]
  pce   H_s + s                                                  [position-calibrated entropy]
  ent   raw step-entropy threshold rule (direction and tau chosen on the training chains)
"""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .calibrators import decile_weights_nested, fit_scaled, abort_scores
from .features import NESTED_COLS, chain_features
from .metrics import MIN_STEP

PROB_GRID = np.linspace(0.05, 0.95, 91)
VARIANTS = ["main", "d2d", "inv", "pce", "ent"]
METRIC_KEYS = ["aa", "tcaa_at_aa", "tpr", "fpr", "tcaa"]


class Setting:
    """Chains of one setting as feature arrays: F[c] (n_steps x 8), labels y (1 = correct), question groups g."""

    def __init__(self, records):
        feats = [chain_features(r) for r in records]
        keep = [i for i, f in enumerate(feats) if len(f) > MIN_STEP]
        self.F = [feats[i] for i in keep]
        self.y = np.array([int(bool(records[i].get("correct"))) for i in keep])
        qid = {}
        self.g = np.array([qid.setdefault(records[i].get("question", str(i)), len(qid)) for i in keep])


def evaluate(S, idx, scores, thr):
    """[AA, TCAA, TPR, FPR] for the rule: abort at the first step >= MIN_STEP with score >= thr."""
    a = {0: [], 1: []}; g = {0: [], 1: []}
    for c in idx:
        p = scores[c]; T = len(p)
        hit = np.nonzero(p[MIN_STEP:] >= thr)[0]
        y = S.y[c]
        a[y].append(len(hit) > 0)
        g[y].append((T - (hit[0] + MIN_STEP)) / T if len(hit) else 0.0)
    tpr, fpr = np.mean(a[0]), np.mean(a[1])
    return np.array([tpr - fpr, np.mean(g[0]) - np.mean(g[1]), tpr, fpr])


def best_thr(S, idx, scores, grid, obj=0):
    """Threshold on ``grid`` maximizing AA (obj=0) or TCAA (obj=1) on chains ``idx``."""
    return grid[int(np.argmax([evaluate(S, idx, scores, t)[obj] for t in grid]))]


def fit_predict(S, tr, te, variant):
    """Fit on chains tr; return {chain: per-step abort score} for chains te."""
    cols = NESTED_COLS[variant]
    X = np.vstack([S.F[c][:, cols] for c in tr])
    y = np.concatenate([np.full(len(S.F[c]), S.y[c]) for c in tr])
    w = None
    if variant == "inv":
        w = decile_weights_nested(np.concatenate([np.full(len(S.F[c]), len(S.F[c])) for c in tr]))
    sc, m = fit_scaled(X, y, sample_weight=w, max_iter=3000)
    return {c: abort_scores(sc, m, S.F[c][:, cols]) for c in te}


def threshold_rule(S, tr, te, obj, col, signs=(1, -1)):
    """Raw-signal threshold rule on feature column ``col``: score = sign * x_s, abort when score >= tau.

    The sign (among ``signs``) and tau (grid: percentiles 50-99.9 of the training scores) are chosen on the
    training chains. Returns ([AA, TCAA, TPR, FPR] on te, chosen sign).
    """
    best = (-9, None, None, None)
    for sign in signs:
        sc = {c: sign * S.F[c][:, col] for c in list(tr) + list(te)}
        grid = np.percentile(np.concatenate([sc[c] for c in tr]), np.linspace(50, 99.9, 80))
        t = best_thr(S, tr, sc, grid, obj)
        m = evaluate(S, tr, sc, t)[obj]
        if m > best[0]:
            best = (m, sc, t, sign)
    return evaluate(S, te, best[1], best[2]), best[3]


def entropy_rule(S, tr, te, obj):
    """The entropy rule of Supplement R: two directions allowed, chosen on the training chains."""
    return threshold_rule(S, tr, te, obj, col=3, signs=(1, -1))[0]


def outer_folds(S, seed):
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(S.y)), S.y, S.g)


def inner_folds(S, tr, seed):
    return StratifiedGroupKFold(4, shuffle=True, random_state=seed + 100).split(np.zeros(len(tr)), S.y[tr], S.g[tr])


def run_one(S, variant, seed):
    """Mean over outer folds of [AA@AA-tau, TCAA@AA-tau, TPR, FPR, TCAA@TCAA-tau]."""
    res = []
    for tr, te in outer_folds(S, seed):
        if variant == "ent":
            res.append(np.append(entropy_rule(S, tr, te, 0), entropy_rule(S, tr, te, 1)[1])); continue
        te_sc = fit_predict(S, tr, te, variant)
        if variant == "main":
            sel_idx, sel_sc = te, te_sc
        else:
            sel_sc = {}
            for itr, iva in inner_folds(S, tr, seed):
                sel_sc.update(fit_predict(S, tr[itr], tr[iva], variant))
            sel_idx = tr
        m_aa = evaluate(S, te, te_sc, best_thr(S, sel_idx, sel_sc, PROB_GRID, 0))
        m_tc = evaluate(S, te, te_sc, best_thr(S, sel_idx, sel_sc, PROB_GRID, 1))
        res.append(np.append(m_aa, m_tc[1]))
    return np.mean(res, axis=0)


def summarize(r):
    """r: (seeds x 5) array from run_one -> dict in percentage points (+ SD of AA over seeds)."""
    r = np.asarray(r)
    out = {k: float(r[:, i].mean() * 100) for i, k in enumerate(METRIC_KEYS)}
    out["aa_sd_seeds"] = float(r[:, 0].std() * 100)
    return out


def run_setting(model, bench, records, seeds=3, variants=VARIANTS):
    S = Setting(records)
    out = {"model": model, "bench": bench, "n": int(len(S.y)), "n_correct": int(S.y.sum()),
           "unique_q": int(len(set(S.g)))}
    for v in variants:
        out[v] = summarize([run_one(S, v, s) for s in range(seeds)])
    return out


def run_rule(S, col, signs, seeds=3):
    """Any-step / entropy threshold rule under the nested protocol, with a fixed set of allowed directions.

    Returns the metrics dict of :func:`summarize` plus the fold SE of AA and the sign picked per fold.
    """
    res, picked, se = [], [], []
    for seed in range(seeds):
        fr = []
        for tr, te in outer_folds(S, seed):
            m0, s0 = threshold_rule(S, tr, te, 0, col, signs)
            m1, _ = threshold_rule(S, tr, te, 1, col, signs)
            fr.append(np.append(m0, m1[1])); picked.append(int(s0))
        fr = np.array(fr)
        res.append(fr.mean(axis=0)); se.append(fr[:, 0].std(ddof=1) / np.sqrt(len(fr)))
    out = summarize(res)
    out["aa_se_folds"] = float(np.mean(se) * 100)
    out["aa_tau_sign_per_fold"] = picked
    return out
