"""Table 3: position calibration of two monitoring signals (Qwen3-8B, GSM8K, n = 1,000).

Rows (AA in pp):
  Baseline     the signal alone with the Youden-optimal threshold on all chains (in-sample upper bound):
               entropy: 50 thresholds at percentiles 5-95 of the step entropies; abort when H_s >= tau, s >= 2
               PRM:     50 thresholds between the 5th and 95th percentile of the PRM abort scores
  +Position    3-feature logistic regression [signal, s, s/T] (C = 0.1, balanced), 5-fold GroupKFold by
               question, steps s >= 2 of chains with >= 3 steps; a chain is aborted when P(wrong) >= 0.5
  D2D-LogReg   for reference: the July probe (11-column step matrix, 5-fold StratifiedKFold, tau tuned on the
               scored fold) on the chains before the hidden-state pass (trajectories_pre_hidden/), which is the
               run behind the printed +51.5; the main-protocol value on the main file is reported as well

The PRM rows need per-step Math-Shepherd scores (``scripts/pipeline/prm_score.py``, GPU, needs the chains'
step texts, which are not part of the text-free dataset). Pass them with --prm-scores; without the file only
the entropy rows are computed.

Folds: GroupKFold orders groups by their labels; the released data replaces the question text by its hash,
and scikit-learn changed GroupKFold between 1.5 and 1.9, so the +Position rows can differ by about 1-2 pp
from the paper (see README).

CPU only, about 1 min.

Usage:
  python scripts/table3_recalibration.py [--prm-scores outputs/prm/prm_scores_qwen3-8b__gsm8k.json]
Output: <out-dir>/table3/table3.json
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from _common import parser, dump

from d2d.data import load_setting, load_records, setting_file
from d2d.paths import out_dir
from d2d.protocol_main import run_logreg_cv, run_probe_cv

MIN_STEP = 2


def chain_aa(records, abort):
    correct = [r for r in records if r.get("correct")]
    wrong = [r for r in records if not r.get("correct")]
    tpr = sum(1 for r in wrong if abort.get(r["id"], False)) / max(len(wrong), 1)
    fpr = sum(1 for r in correct if abort.get(r["id"], False)) / max(len(correct), 1)
    return tpr - fpr, tpr, fpr


def entropy_baseline(records):
    all_ent = [e for r in records for e in r.get("step_entropies", [])]
    best = (-99, 0, 0)
    for thr in np.percentile(all_ent, np.linspace(5, 95, 50)):
        abort = {r["id"]: any(e >= thr for i, e in enumerate(r.get("step_entropies", [])) if i >= 2)
                 for r in records}
        aa, tpr, fpr = chain_aa(records, abort)
        if aa > best[0]:
            best = (aa, tpr, fpr)
    return best


def prm_baseline(records, scores_by_id):
    all_scores = [s for sc in scores_by_id.values() for s in sc]
    best = (-99, 0.0)
    for thr in np.linspace(np.percentile(all_scores, 5), np.percentile(all_scores, 95), 50):
        abort = {rid: any(sc >= thr for i, sc in enumerate(scores) if i >= MIN_STEP)
                 for rid, scores in scores_by_id.items()}
        aa, _, _ = chain_aa(records, abort)
        if aa > best[0]:
            best = (aa, float(thr))
    return best


def with_position(records, signal_by_id):
    """3-feature LogReg [signal, s, s/T] with GroupKFold(5) by question; returns (mean AA, SD) over folds."""
    X, y, groups, ids = [], [], [], []
    for r in records:
        sig = signal_by_id.get(r["id"], [])
        T = len(sig)
        if T < MIN_STEP + 1:
            continue
        qid = r.get("question", r["id"])[:80]
        for s, h in enumerate(sig):
            if s < MIN_STEP:
                continue
            X.append([h, s, s / max(T, 1)]); y.append(int(r.get("correct", False)))
            groups.append(qid); ids.append(r["id"])
    X, y = np.array(X), np.array(y)
    fold_aa = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        sc = StandardScaler()
        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        probs = clf.predict_proba(sc.transform(X[te]))[:, 0]          # P(wrong)
        chain_probs = {}
        for i, p in zip(te, probs):
            chain_probs.setdefault(ids[i], []).append(p)
        abort = {cid: any(p >= 0.5 for p in ps) for cid, ps in chain_probs.items()}
        fold_aa.append(chain_aa([r for r in records if r["id"] in abort], abort)[0])
    return float(np.mean(fold_aa)), float(np.std(fold_aa))


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--prm-scores", default=None, help="JSON {chain id: [per-step PRM abort score]}")
    args = ap.parse_args()
    recs = load_setting("Qwen3-8B", "GSM8K", args.data_dir)
    print(f"Qwen3-8B / GSM8K: {len(recs)} chains, {sum(bool(r['correct']) for r in recs)} correct", flush=True)
    out = {}
    aa, tpr, fpr = entropy_baseline(recs)
    out["entropy"] = {"baseline_aa": 100 * aa, "baseline_tpr": 100 * tpr, "baseline_fpr": 100 * fpr}
    m, sd = with_position(recs, {r["id"]: r.get("step_entropies", []) for r in recs})
    out["entropy"].update({"position_aa": 100 * m, "position_sd": 100 * sd, "gain_pp": 100 * (m - aa)})
    if args.prm_scores:
        scores = json.load(open(args.prm_scores))
        aa_p, thr = prm_baseline(recs, scores)
        m_p, sd_p = with_position(recs, scores)
        out["prm"] = {"baseline_aa": 100 * aa_p, "baseline_thr": thr, "position_aa": 100 * m_p,
                      "position_sd": 100 * sd_p, "gain_pp": 100 * (m_p - aa_p)}
    else:
        print("PRM rows skipped: pass --prm-scores (scripts/pipeline/prm_score.py, GPU)")
    pre = load_records(setting_file("Qwen3-8B", "GSM8K", args.data_dir, pre_hidden=True))
    f = np.array(run_probe_cv(pre))
    out["d2d_logreg_aa"] = 100 * float(f[:, 0].mean())
    out["d2d_logreg_tpr_fpr"] = [100 * float(f[:, 1].mean()), 100 * float(f[:, 2].mean())]
    out["d2d_logreg_aa_main_protocol"] = 100 * run_logreg_cv(recs)[1]
    for k in ("entropy", "prm"):
        if k in out:
            print(f"{k:8s} baseline {out[k]['baseline_aa']:+.1f}  +position {out[k]['position_aa']:+.1f}  "
                  f"gain {out[k]['gain_pp']:+.1f}")
    print(f"D2D-LogReg {out['d2d_logreg_aa']:+.1f}")
    dump(out, out_dir(args.out_dir, "table3") / "table3.json")
