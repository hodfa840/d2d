"""Main-table threshold protocol (Table 2).

5-fold StratifiedKFold over chains (shuffle, seed 42). In each fold the calibrator is fit on the training
chains and the abort threshold tau is tuned as a hyperparameter on the fold's held-out (validation) chains:
tau maximizes AA over ``TAU_GRID_MAIN``, and TCAA is reported at that tau. Reported values are the means over
the 5 folds; the SE shown in Table 2 is SD(ddof=1) / sqrt(5) over folds.

Supplement R repeats the table with nested threshold selection (:mod:`d2d.protocol_nested`).
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .calibrators import decile_weights_main, fit_scaled, abort_scores
from .features import step_matrix, probe_matrix11
from .metrics import best_abort_advantage

TAU_GRID_MAIN = np.linspace(0.05, 0.95, 80)


def aa_tcaa_at_thr(chains, scores_by_chain, steps_by_chain, chain_lengths, thr, min_step=2):
    """(AA, TCAA, TPR, FPR) of the first-crossing rule; chains are indexed 0..len(chains)-1."""
    wrong_ids = [i for i, c in enumerate(chains) if not c.get("correct")]
    correct_ids = [i for i, c in enumerate(chains) if c.get("correct")]

    def first_abort_step(cid):
        for s, step in zip(scores_by_chain.get(cid, []), steps_by_chain.get(cid, [])):
            if step >= min_step and s >= thr:
                return step
        return None

    tpr_vals, fpr_vals, g_vals, c_vals = [], [], [], []
    for cid in wrong_ids:
        s = first_abort_step(cid); T = chain_lengths.get(cid, 1)
        tpr_vals.append(1 if s is not None else 0)
        g_vals.append((T - s) / T if s is not None else 0.0)
    for cid in correct_ids:
        s = first_abort_step(cid); T = chain_lengths.get(cid, 1)
        fpr_vals.append(1 if s is not None else 0)
        c_vals.append((T - s) / T if s is not None else 0.0)
    tpr = float(np.mean(tpr_vals)) if tpr_vals else 0.0
    fpr = float(np.mean(fpr_vals)) if fpr_vals else 0.0
    tcaa = float(np.mean(g_vals)) - float(np.mean(c_vals)) if (g_vals and c_vals) else 0.0
    return tpr - fpr, tcaa, tpr, fpr


def run_logreg_cv(records, feat_indices=None, use_iw=False, n_splits=5, seed=42):
    """D2D-LogReg (all 11 step-matrix columns) or D2D-Inv (``feat_indices`` without position,
    ``use_iw=True``) under the main protocol.

    Returns (mean TCAA, mean AA, SD of TCAA over folds, per-fold list of {aa, tcaa, thr}).
    """
    X_full, y_full, cids, step_idx, _ = step_matrix(records)
    if feat_indices is not None:
        X_full = X_full[:, feat_indices]
    n_chains = len(records)
    chain_y = np.array([int(r["correct"]) for r in records])
    clens = {i: max(len(r.get("steps", [])), 1) for i, r in enumerate(records)}
    scores_by_chain = {i: [] for i in range(n_chains)}
    steps_by_chain = {i: [] for i in range(n_chains)}
    folds = []
    for tr_ch, va_ch in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.arange(n_chains), chain_y):
        tr_mask, va_mask = np.isin(cids, tr_ch), np.isin(cids, va_ch)
        w = decile_weights_main(records, cids[tr_mask]) if use_iw else None
        sc, m = fit_scaled(X_full[tr_mask], y_full[tr_mask], sample_weight=w, max_iter=1000, random_state=seed)
        for s, cid, step in zip(abort_scores(sc, m, X_full[va_mask]), cids[va_mask], step_idx[va_mask]):
            scores_by_chain[cid].append(float(s))
            steps_by_chain[cid].append(int(step))
        va_records = [records[c] for c in va_ch]
        va_sb = {new: scores_by_chain[old] for new, old in enumerate(va_ch)}
        va_st = {new: steps_by_chain[old] for new, old in enumerate(va_ch)}
        va_len = {new: clens[old] for new, old in enumerate(va_ch)}
        best = (-1.0, 0.5, 0.0, 0.0, 0.0)
        for t in TAU_GRID_MAIN:
            aa_t, tcaa_t, tpr_t, fpr_t = aa_tcaa_at_thr(va_records, va_sb, va_st, va_len, t)
            if aa_t > best[0]:
                best = (aa_t, t, tcaa_t, tpr_t, fpr_t)
        folds.append({"aa": best[0], "tcaa": best[2], "thr": float(best[1]), "tpr": best[3], "fpr": best[4]})
    return (float(np.mean([f["tcaa"] for f in folds])), float(np.mean([f["aa"] for f in folds])),
            float(np.std([f["tcaa"] for f in folds], ddof=1)), folds)


def run_probe_cv(records, seed=42, n_splits=5):
    """D2D-LogReg as in the July probe runs (Table 3's D2D-LogReg row, ActionabilityBench): all 11 columns of
    :func:`d2d.features.probe_matrix11`, 5-fold StratifiedKFold over chains (shuffle, seed), tau tuned on the
    scored fold over arange(0.3, 0.95, 0.05). Returns per-fold (AA, TPR, FPR)."""
    X, y, cids = probe_matrix11(records)
    uc = np.unique(cids)
    lab = np.array([int(records[c].get("correct", False)) for c in uc])
    folds = []
    for tr_i, te_i in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(uc, lab):
        trs, tes = set(uc[tr_i]), set(uc[te_i])
        tr = np.array([c in trs for c in cids]); te = np.array([c in tes for c in cids])
        sc, m = fit_scaled(X[tr], y[tr], max_iter=1000)
        sbc, lbc = {}, {}
        for cid, s in zip(cids[te], abort_scores(sc, m, X[te])):
            sbc.setdefault(cid, []).append(s); lbc[cid] = int(records[cid].get("correct", False))
        folds.append(best_abort_advantage(sbc, lbc))
    return folds
