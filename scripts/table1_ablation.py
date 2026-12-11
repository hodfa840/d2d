"""Table 1: build-up ablation and D2D-Inv on the primary set (DS-Math-7B-RL, MATH-Hard, n = 2,000).

Rows and the code path behind each (main protocol: 5-fold CV over chains, tau tuned on the scored fold):
  Any-step                in-sample velocity rule (v_s below its 5th percentile at a step s >= 2)
  Position only (LogReg)  LogReg on [s, s/T]                  -- build-up CV, tau grid linspace(0.1, 0.9, 50)
  + Entropy               LogReg on [H_s, s, s/T, dH_s, sigma2_H]
  Full D2D (8 features)   LogReg on [v_s, c_s, e_s, H_s, s, s/T, dH_s, sigma2_H]
  Position only, per-fold LogReg / GBT on [s, s/T] with tau tuned on a held-back part of the training
                          chains (the dagger footnote's "+13" and the GBT row)
  D2D-Inv                 11-column step matrix without s, s/T; inverse-frequency length-decile weights;
                          question-grouped StratifiedGroupKFold(5); tau grid arange(0.3, 0.95, 0.05)

Reported: mean AA over the 5 folds and SE = SD(folds) / sqrt(5).

Note on D2D-Inv: the run behind the paper grouped questions with Python's per-process salted string hash, so
its folds cannot be recreated; this script uses deterministic question ids. Expect a value within about
+-3 pp of the paper's +31.8 (re-running the original code under different hash seeds gives 29.1-33.8).

CPU only, about 5 min.

Usage:
  python scripts/table1_ablation.py
Output: <out-dir>/table1/table1.json and table1_body.tex
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from _common import parser, dump

from d2d.data import load_primary
from d2d.features import step_matrix, probe_matrix11, F11_POSITION, F11_ENTROPY_POS, F11_D2D8, F11_ALL, F11_INV
from d2d.paths import out_dir

SEED = 42
SQ5 = np.sqrt(5)


# ── build-up rows ────────────────────────────────────────────────────────────
def anystep_buildup(records, v_pct=5):
    v_vals = [s["v_s"] for r in records for s in r.get("steps", []) if s.get("v_s") is not None]
    v_min = float(np.percentile(v_vals, v_pct))

    def aborted(r):
        return any(i >= 2 and (1.0 if s.get("v_s") is None else s["v_s"]) < v_min
                   for i, s in enumerate(r.get("steps", [])))
    tpr = np.mean([aborted(r) for r in records if not r["correct"]])
    fpr = np.mean([aborted(r) for r in records if r["correct"]])
    return float(tpr - fpr)


def aa_from_scores(chain_list, scores, steps, records, thr, min_step=2):
    wrong = [i for i in chain_list if not records[i]["correct"]]
    correct = [i for i in chain_list if records[i]["correct"]]

    def aborted(cid):
        return any(s >= thr and st >= min_step for s, st in zip(scores.get(cid, []), steps.get(cid, [])))
    tpr = np.mean([aborted(i) for i in wrong]) if wrong else 0.0
    fpr = np.mean([aborted(i) for i in correct]) if correct else 0.0
    return float(tpr - fpr)


def buildup_cv(records, X, y, cids, sidx, cols):
    chain_y = np.array([int(r["correct"]) for r in records])
    X_sub, fold_aa = X[:, cols], []
    for tr_ch, va_ch in StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(len(records)), chain_y):
        tr, va = np.isin(cids, tr_ch), np.isin(cids, va_ch)
        sc = StandardScaler()
        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
        clf.fit(sc.fit_transform(X_sub[tr]), y[tr])
        p = 1.0 - clf.predict_proba(sc.transform(X_sub[va]))[:, 1]
        sb, st = {}, {}
        for v, c, s in zip(p, cids[va], sidx[va]):
            sb.setdefault(c, []).append(float(v)); st.setdefault(c, []).append(int(s))
        fold_aa.append(max(aa_from_scores(va_ch, sb, st, records, t) for t in np.linspace(0.1, 0.9, 50)))
    return fold_aa


# ── per-fold position-only rows (LogReg and GBT) ─────────────────────────────
def pos_features(records):
    rows, labels, cids = [], [], []
    for ci, rec in enumerate(records):
        steps = rec.get("steps", []); T = len(steps)
        for i, s in enumerate(steps):
            if s.get("v_s") is None:
                continue
            rows.append([float(i), float(i) / max(T - 1, 1)]); labels.append(int(rec.get("correct", False)))
            cids.append(ci)
    return np.array(rows, dtype=np.float32), np.array(labels), np.array(cids)


def _chain_aa(records, cids_sub, probs, tau):
    aborts, chain_abort = probs < tau, {}
    for j, cid in enumerate(cids_sub):
        if j < 2:          # as run: skips the first two rows of the fold array (not per chain)
            continue
        chain_abort[cid] = chain_abort.get(cid, False) or bool(aborts[j])
    w = [c for c in np.unique(cids_sub) if not records[c]["correct"]]
    c_ = [c for c in np.unique(cids_sub) if records[c]["correct"]]
    if not w or not c_:
        return None
    return sum(chain_abort.get(c, False) for c in w) / len(w) - sum(chain_abort.get(c, False) for c in c_) / len(c_)


def perfold_cv(records, use_gbt):
    X, y, cids = pos_features(records)
    uc = np.unique(cids)
    labels = np.array([int(records[c]["correct"]) for c in uc])
    fold_aa = []
    for tr_idx, te_idx in StratifiedKFold(5, shuffle=True, random_state=SEED).split(uc, labels):
        tr_chains, te_chains = set(uc[tr_idx]), set(uc[te_idx])
        tr = np.array([c in tr_chains for c in cids]); te = np.array([c in te_chains for c in cids])
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr]); X_te = sc.transform(X[te])
        n_val = max(1, int(0.2 * len(tr_chains)))
        val_chains = set(list(tr_chains)[-n_val:])          # held-back part of the training chains
        va = np.array([c in val_chains for c in cids])
        clf = (GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                          random_state=SEED) if use_gbt
               else LogisticRegression(C=0.1, max_iter=1000, random_state=SEED))
        clf.fit(X_tr, y[tr])
        pv = clf.predict_proba(sc.transform(X[va]))[:, 1]
        best_aa, best_tau = -1.0, 0.5
        for tau in np.linspace(0.05, 0.95, 50):
            aa = _chain_aa(records, cids[va], pv, tau)
            if aa is not None and aa > best_aa:
                best_aa, best_tau = aa, tau
        fold_aa.append(_chain_aa(records, cids[te], clf.predict_proba(X_te)[:, 1], best_tau) or 0.0)
    return fold_aa


# ── D2D-Inv (11-column probe matrix, question-grouped folds) ─────────────────
def d2d_inv(records):
    X, y, cids = probe_matrix11(records)
    uc = np.unique(cids)
    labels = np.array([int(records[c].get("correct", False)) for c in uc])
    qid = {}
    groups = np.array([qid.setdefault(records[c].get("question", str(c)), len(qid)) for c in uc])
    lengths = np.array([len(records[c].get("steps", [])) for c in uc])
    edges = np.percentile(lengths, np.linspace(0, 100, 11))

    def weights(sub):
        u = np.unique(sub)
        dec = np.digitize([len(records[c].get("steps", [])) for c in u], edges[1:-1])
        cnt = np.bincount(dec, minlength=10).clip(min=1)
        c2d = dict(zip(u, dec))
        w = np.array([1.0 / cnt[c2d[c]] for c in sub], dtype=np.float32)
        return w / (w.sum() / len(w))

    folds, aurocs = [], []
    for tr_i, te_i in StratifiedGroupKFold(n_splits=5).split(uc, labels, groups=groups):
        trs, tes = set(uc[tr_i]), set(uc[te_i])
        tr = np.array([c in trs for c in cids]); te = np.array([c in tes for c in cids])
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr][:, F11_INV]); Xte = sc.transform(X[te][:, F11_INV])
        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, y[tr], sample_weight=weights(cids[tr]))
        p = clf.predict_proba(Xte)[:, 1]
        aurocs.append(roc_auc_score(y[te], p))
        sb, lab = {}, {}
        for cid, pr in zip(cids[te], p):
            sb.setdefault(cid, []).append(1 - pr); lab[cid] = int(records[cid].get("correct", False))
        best = -99
        for thr in np.arange(0.3, 0.95, 0.05):
            ab = {c: any(i >= 2 and s >= thr for i, s in enumerate(v)) for c, v in sb.items()}
            w = [c for c in lab if lab[c] == 0]; cc = [c for c in lab if lab[c] == 1]
            aa = (sum(ab[c] for c in w) / len(w) if w else 0) - (sum(ab[c] for c in cc) / len(cc) if cc else 0)
            best = max(best, aa)
        folds.append(best)
    return folds, float(np.mean(aurocs))


def stat(folds):
    f = np.asarray(folds) * 100
    return {"aa": float(f.mean()), "aa_se": float(f.std() / SQ5), "aa_se_ddof1": float(f.std(ddof=1) / SQ5),
            "fold_aa": f.round(2).tolist()}


if __name__ == "__main__":
    ap = parser(__doc__)
    args = ap.parse_args()
    recs = load_primary(2000, args.data_dir)
    print(f"{len(recs)} chains, {sum(bool(r['correct']) for r in recs)} correct", flush=True)
    X, y, cids, sidx, _ = step_matrix(recs)
    out = {"anystep": {"aa": 100 * anystep_buildup(recs), "aa_se": 0.0}}
    for key, cols in (("position", F11_POSITION), ("entropy_pos", F11_ENTROPY_POS), ("d2d8", F11_D2D8),
                      ("d2d11", F11_ALL)):
        out[key] = stat(buildup_cv(recs, X, y, cids, sidx, cols))
        print(f"  {key:12s} AA {out[key]['aa']:+.1f} +- {out[key]['aa_se']:.1f}", flush=True)
    out["position_perfold"] = stat(perfold_cv(recs, use_gbt=False))
    out["position_gbt"] = stat(perfold_cv(recs, use_gbt=True))
    inv_folds, inv_auroc = d2d_inv(recs)
    out["d2d_inv"] = {**stat(inv_folds), "step_auroc": inv_auroc}
    base = out["anystep"]["aa"]
    rows = [("Any-step", "---", "anystep"), ("Position only (LogReg)", r"$s$, $s/\hat{T}$", "position"),
            ("Position only, per fold (LogReg)", r"$s$, $s/\hat{T}$", "position_perfold"),
            ("Position only (GBT)", r"$s$, $s/\hat{T}$", "position_gbt"),
            (r"$+$ Entropy", r"$+H_s$, $\sigma^2_H$, $\Delta H_s$", "entropy_pos"),
            ("Full D2D (8 feat)", "all 8 features", "d2d8"),
            ("D2D-Inv", "no pos., decile-wt.", "d2d_inv")]
    tex = ["% Table 1 body, generated by scripts/table1_ablation.py (AA = mean +- SE over 5 folds)"]
    for lab, feat, k in rows:
        a, se = out[k]["aa"], out[k]["aa_se"]
        d = "---" if k == "anystep" else f"{a - base:+.1f}"
        tex.append(f"{lab} & {feat} & ${a:+.1f}\\pmse{{{se:.1f}}}$ & {d} \\\\")
        print(f"{lab:34s} {a:+6.1f} +- {se:.1f}   delta {d}")
    od = out_dir(args.out_dir, "table1")
    dump(out, od / "table1.json")
    (od / "table1_body.tex").write_text("\n".join(tex) + "\n")
