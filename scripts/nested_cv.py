"""Supplement R (Table S13): nested threshold selection for the logistic calibrators and the entropy rule.

For every setting and seed: outer 5-fold question-grouped CV; tau chosen on inner grouped out-of-fold
predictions of the training folds (fitted scores) or on the training chains (entropy rule); the held-out
fold is scored once. Variants: main (8 features incl. s/T, tau tuned on the scored fold, i.e. the
main-table rule), d2d (D2D-LogReg), inv (D2D-Inv), pce (position-calibrated entropy), ent (entropy rule).
Metrics per variant (pp): aa, tcaa_at_aa, tpr, fpr, tcaa (at the TCAA-optimal tau), aa_sd_seeds.

CPU only. Runtime: about 20-30 min for all 16 settings with 16 jobs (3 seeds).

Usage:
  python scripts/nested_cv.py [--seeds 3] [--jobs 16] [--only "Qwen3-8B GPQA"]
Output: <out-dir>/nested_cv/results.json (then scripts/nested_causal.py, scripts/nested_baselines.py,
        scripts/supp_r_table.py)
"""
from _common import parser, dump

from joblib import Parallel, delayed

from d2d.data import list_settings, load_records
from d2d.paths import out_dir
from d2d.protocol_nested import run_setting, VARIANTS


def one(model, bench, path, seeds, variants):
    out = run_setting(model, bench, load_records(path), seeds=seeds, variants=variants)
    print(f"{model:9s} {bench:9s} " + "  ".join(
        f"{v}:{out[v]['aa']:+5.1f}/{out[v]['tcaa']:+5.1f}" for v in variants), flush=True)
    return out


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", default="", help="comma-separated substrings of 'model bench', e.g. 'DS-Math GSM8K,Qwen2.5 ARC'")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()
    variants = args.variants.split(",")
    todo = [t for t in list_settings(args.data_dir)
            if not args.only or any(o.strip() in f"{t[0]} {t[1]}" for o in args.only.split(","))]
    results = Parallel(n_jobs=args.jobs)(delayed(one)(m, b, p, args.seeds, variants) for m, b, p in todo)
    name = "results.json" if not args.only else "results_subset.json"
    dump(results, out_dir(args.out_dir, "nested_cv") / name)
