"""ActionabilityBench evaluation (Supplement, Table S8): AA per pairwise stress condition.

Conditions (correct quadrant + wrong quadrant): easy (C-short + W-long), ctrl_short (C-short + W-short),
ctrl_long (C-long + W-long), confound_flip (C-long + W-short), plus all quadrants pooled. Truncated traces
are excluded. Methods: Any-step, Window=3, Entropy-85 (in-sample rules), D2D-LogReg and D2D-Causal
(5-fold CV inside each condition). See d2d/actionability.py.

About 1 min on CPU without D2D-Causal (--no-causal); D2D-Causal adds about 20 min on a GPU.

Usage:
  python scripts/evaluate_actionability_bench.py [--no-causal]
Output: <out-dir>/actionability_bench/evaluation_report.json
"""
import numpy as np

from _common import parser, dump

from d2d.actionability import evaluate, PAIRS, METHODS
from d2d.data import load_actionability_bench
from d2d.paths import out_dir

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    np.random.seed(args.seed)
    recs = load_actionability_bench(args.data_dir)
    rep = evaluate(recs, causal=not args.no_causal, seed=args.seed)
    print(f"{rep['n_clean']} clean traces ({rep['n_truncated']} truncated excluded); {rep['quadrant_counts']}")
    print(f"{'condition':15s}" + "".join(f"{m:>12s}" for m in METHODS))
    for name, res in list(rep["by_pair"].items()) + [("overall", rep["overall"])]:
        print(f"{name:15s}" + "".join(f"{100 * res[m]['adv']:+12.1f}" if m in res else f"{'-':>12s}" for m in METHODS))
    dump(rep, out_dir(args.out_dir, "actionability_bench") / "evaluation_report.json")
