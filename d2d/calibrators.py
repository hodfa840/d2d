"""D2D-LogReg, D2D-Inv and position-calibrated entropy (PCE).

All three are a standardized logistic regression (C = 0.1, balanced classes) that predicts
P(chain correct | x_s) from the step features x_s. The abort score of a step is 1 - P(correct).

* D2D-LogReg: the full feature set (with position s and relative position s/T).
* D2D-Inv:    no position features, and every training step is weighted by its chain's length decile.
* PCE:        entropy plus position only.

Two length-decile weightings exist, one per threshold protocol (kept as they were run):
:func:`decile_weights_main` (main tables) and :func:`decile_weights_nested` (Supplement R).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

C_LOGREG = 0.1


def logreg(max_iter=1000, random_state=None):
    return LogisticRegression(C=C_LOGREG, max_iter=max_iter, random_state=random_state, class_weight="balanced")


def fit_scaled(X, y, sample_weight=None, max_iter=1000, random_state=None):
    """Fit StandardScaler + logistic regression; returns (scaler, model)."""
    sc = StandardScaler().fit(X)
    m = logreg(max_iter=max_iter, random_state=random_state)
    m.fit(sc.transform(X), y, sample_weight=sample_weight)
    return sc, m


def abort_scores(sc, m, X):
    """Per-step abort score 1 - P(correct)."""
    return 1.0 - m.predict_proba(sc.transform(X))[:, 1]


def decile_weights_main(records, step_chain_ids):
    """Main-protocol D2D-Inv weights (Table 2): chain weight 1 / (0.1 + d/9) for length decile d = 0..9.

    Deciles are taken over the step counts of all chains; weights are normalized to mean 1 over chains
    and returned per training step (``step_chain_ids`` gives each step's chain).
    """
    lengths = [max(len(r.get("steps", [])), 1) for r in records]
    deciles = np.percentile(lengths, np.arange(0, 100, 10))
    chain_w = np.zeros(len(records))
    for ci, L in enumerate(lengths):
        dec = int(np.searchsorted(deciles, L, side="right")) - 1
        dec = min(max(dec, 0), 9)
        chain_w[ci] = 1.0 / (0.1 + dec / 9.0)
    chain_w /= chain_w.mean()
    return chain_w[step_chain_ids]


def decile_weights_nested(step_chain_lengths):
    """Nested-protocol D2D-Inv weights (Supplement R): inverse frequency of the length decile.

    ``step_chain_lengths`` holds, for every training step, the length of its chain. Deciles are taken over
    these values; weights are normalized to mean 1 over steps.
    """
    L = np.asarray(step_chain_lengths)
    dec = np.digitize(L, np.percentile(L, np.arange(10, 100, 10)))
    cnt = np.bincount(dec, minlength=10).astype(float)
    w = 1.0 / cnt[dec]
    return w * (len(w) / w.sum())
