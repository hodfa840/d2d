"""Deployment metrics.

An abort policy scores every step s >= MIN_STEP of a chain and aborts the chain at the first step
whose abort score reaches the threshold tau.

* AbortAdvantage  AA   = TPR_wrong - FPR_correct
  (TPR: fraction of wrong chains aborted; FPR: fraction of correct chains aborted).
* Token-Calibrated AA  TCAA = E[(T - s*)/T | wrong] - E[(T - s*)/T | correct]
  where s* is the abort step and T the chain length; chains that are not aborted contribute 0.

All values are fractions here; the scripts report percentage points (x100).
"""
import numpy as np

MIN_STEP = 2          # aborts are allowed from the third step on (s >= 2, 0-based)


def first_abort(scores, thr, min_step=MIN_STEP):
    """Index of the first step s >= min_step with scores[s] >= thr, or None."""
    hit = np.nonzero(np.asarray(scores)[min_step:] >= thr)[0]
    return int(hit[0]) + min_step if len(hit) else None


def aa_tcaa(scores_by_chain, labels, thr, lengths=None, min_step=MIN_STEP):
    """(AA, TCAA, TPR, FPR) of the first-crossing rule.

    scores_by_chain: dict chain -> per-step abort scores (higher = abort);
    labels: dict chain -> 1 if the chain is correct; lengths: dict chain -> T (default: len(scores)).
    """
    ab, frac = {0: [], 1: []}, {0: [], 1: []}
    for c, p in scores_by_chain.items():
        y = int(labels[c])
        T = lengths[c] if lengths is not None else len(p)
        s = first_abort(p, thr, min_step)
        ab[y].append(s is not None)
        frac[y].append((T - s) / T if s is not None else 0.0)
    tpr, fpr = float(np.mean(ab[0])), float(np.mean(ab[1]))
    return tpr - fpr, float(np.mean(frac[0]) - np.mean(frac[1])), tpr, fpr


def delta_se(tpr, fpr, n_wrong, n_correct):
    """Delta-method SE of AA = TPR - FPR (two independent binomial proportions).

    Used for the in-sample baseline columns of Table 2 (any-step AA, entropy AA)."""
    return float(np.sqrt(tpr * (1 - tpr) / max(n_wrong, 1) + fpr * (1 - fpr) / max(n_correct, 1)))


def fold_se(values, ddof=1):
    """SE over CV folds: std(values, ddof) / sqrt(k)."""
    v = np.asarray(values, dtype=float)
    return float(np.std(v, ddof=ddof) / np.sqrt(len(v)))


PROBE_TAU_GRID = np.arange(0.3, 0.95, 0.05)


def abort_advantage(scores_by_chain, labels_by_chain, thr, min_step=MIN_STEP):
    """(AA, TPR, FPR) of the first-crossing rule; labels: 1 = correct."""
    ab = {c: any(i >= min_step and s >= thr for i, s in enumerate(v)) for c, v in scores_by_chain.items()}
    w = [c for c, y in labels_by_chain.items() if y == 0]
    cc = [c for c, y in labels_by_chain.items() if y == 1]
    tpr = sum(ab[c] for c in w) / len(w) if w else 0.0
    fpr = sum(ab[c] for c in cc) / len(cc) if cc else 0.0
    return tpr - fpr, tpr, fpr


def best_abort_advantage(scores_by_chain, labels_by_chain, grid=PROBE_TAU_GRID):
    """(AA, TPR, FPR) at the threshold on ``grid`` maximizing AA on these chains."""
    best = (-99.0, 0.0, 0.0)
    for thr in grid:
        r = abort_advantage(scores_by_chain, labels_by_chain, thr)
        if r[0] > best[0]:
            best = r
    return best
