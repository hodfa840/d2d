"""Supplement R (Table S13): D2D-Causal under nested threshold selection.

Same settings, chain filter, question groups, outer folds (StratifiedGroupKFold, random_state = seed) and
inner folds (4, random_state = seed + 100) as scripts/nested_cv.py. The model is D2D-Causal on 10 features
(s/T dropped); v20 and feature scaling come from the training chains of each fit. Every fit is seeded
(seed * 100 + fold for outer fits, seed * 1000 + fold * 10 + inner fold for inner fits).

GPU recommended: about 2-4 h for all 16 settings on one GPU (3 seeds x 5 outer folds x 5 fits each);
small settings (GPQA-Diamond, HumanEval) take minutes. Results depend slightly on hardware and torch version.

Usage:
  python scripts/nested_causal.py [--seeds 3] [--jobs 4] [--only "Qwen3-8B GPQA"]
Output: <out-dir>/nested_cv/causal_parts/<model>_<bench>.json and, for a full run, causal_results.json
"""
import time

import numpy as np

from _common import parser, dump

from joblib import Parallel, delayed

from d2d.causal import NestedCausalSetting, nested_fit_predict
from d2d.data import list_settings, load_records
from d2d.paths import out_dir
from d2d.protocol_nested import evaluate, best_thr, PROB_GRID, METRIC_KEYS
from sklearn.model_selection import StratifiedGroupKFold


def run_one(S, seed, args, device):
    """Mean over outer folds of [AA@AA-tau, TCAA@AA-tau, TPR, FPR, TCAA@TCAA-tau]."""
    res = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    kw = dict(epochs=args.epochs, lr=args.lr, batch=args.batch, dropout=args.dropout, device=device)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(S.y)), S.y, S.g)):
        te_sc = nested_fit_predict(S, tr, te, seed * 100 + k, **kw)
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed + 100)
        sel_sc = {}
        for j, (itr, iva) in enumerate(inner.split(np.zeros(len(tr)), S.y[tr], S.g[tr])):
            sel_sc.update(nested_fit_predict(S, tr[itr], tr[iva], seed * 1000 + k * 10 + j, **kw))
        m_aa = evaluate(S, te, te_sc, best_thr(S, tr, sel_sc, PROB_GRID, 0))
        m_tc = evaluate(S, te, te_sc, best_thr(S, tr, sel_sc, PROB_GRID, 1))
        res.append(np.append(m_aa, m_tc[1]))
    return np.mean(res, axis=0)


def run_setting(model, bench, path, args, part_dir):
    import torch
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    t0 = time.time()
    S = NestedCausalSetting(load_records(path))
    r = np.array([run_one(S, s, args, device) for s in range(args.seeds)])
    out = {"model": model, "bench": bench, "n": int(len(S.y)), "n_correct": int(S.y.sum()),
           "causal": {k: float(r[:, i].mean() * 100) for i, k in enumerate(METRIC_KEYS)}}
    out["causal"]["aa_sd_seeds"] = float(r[:, 0].std() * 100)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    dump(out, part_dir / f"{model}_{bench}.json")
    print(f"{model:9s} {bench:9s} causal AA {out['causal']['aa']:+5.1f}  TCAA {out['causal']['tcaa']:+5.1f}"
          f"  ({out['minutes']} min)", flush=True)
    return out


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--only", default="", help="comma-separated substrings of 'model bench'")
    args = ap.parse_args()
    od = out_dir(args.out_dir, "nested_cv")
    todo = [t for t in list_settings(args.data_dir)
            if not args.only or any(o.strip() in f"{t[0]} {t[1]}" for o in args.only.split(","))]
    results = Parallel(n_jobs=args.jobs)(delayed(run_setting)(m, b, p, args, od / "causal_parts") for m, b, p in todo)
    if not args.only:
        dump(results, od / "causal_results.json")
