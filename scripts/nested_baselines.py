"""Supplement R (Table S13): any-step and CoDE-Stop columns under nested threshold selection.

* Any-step: abort when v_s < tau (fixed direction, the paper's rule); tau chosen on the training chains of
  each outer fold (grid: percentiles 50-99.9 of the training scores); same folds and seeds as nested_cv.py.
  The two-direction variant (direction also chosen on the training chains) is reported as "v_two_dir".
* CoDE-Stop: the degeneration score has no fitted parameters, so tau is chosen on the training folds directly
  (5-fold StratifiedKFold, seeds 0-2). Needs the probe files of scripts/pipeline/codestop_probe.py (GPU).

CPU only; about 10 min for all settings.

Usage:
  python scripts/nested_baselines.py [--jobs 8] [--codestop-dir outputs/codestop]
Output: <out-dir>/nested_cv/baselines.json
"""
from _common import parser, dump

from joblib import Parallel, delayed

from d2d.baselines import CODESTOP_FILES, load_probes, codestop_nested
from d2d.data import list_settings, load_records, data_dir
from d2d.paths import out_dir
from d2d.protocol_nested import Setting, run_rule

COL_V = 0          # v_s column of protocol_nested.Setting.F


def anystep(model, bench, path):
    S = Setting(load_records(path))
    out = {"model": model, "bench": bench, "n": int(len(S.y)),
           "v_paper_dir": run_rule(S, COL_V, (-1,)),      # score = -v_s: abort when v_s is low
           "v_two_dir": run_rule(S, COL_V, (1, -1))}
    print(f"{model:9s} {bench:9s} any-step {out['v_paper_dir']['aa']:+.1f} "
          f"(two-direction {out['v_two_dir']['aa']:+.1f})", flush=True)
    return out


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated substrings of 'model bench'")
    ap.add_argument("--codestop-dir", default=None,
                    help="directory with <stem>_probes.json (default: <out-dir>/codestop, then <data-dir>/codestop)")
    args = ap.parse_args()
    todo = [t for t in list_settings(args.data_dir)
            if not args.only or any(o.strip() in f"{t[0]} {t[1]}" for o in args.only.split(","))]
    rows = Parallel(n_jobs=args.jobs)(delayed(anystep)(m, b, p) for m, b, p in todo)
    dirs = [args.codestop_dir, out_dir(args.out_dir) / "codestop", data_dir(args.data_dir) / "codestop"]
    cs = []
    for m, b, _ in todo:
        if (m, b) not in CODESTOP_FILES:
            continue
        probes = load_probes((m, b), dirs)
        if probes is None:
            print(f"CoDE-Stop {m} {b}: probe file not found (run scripts/pipeline/codestop_probe.py)")
            continue
        cs.append({"model": m, "bench": b, **codestop_nested(probes)})
        print(f"CoDE-Stop {m} {b}: TCAA {cs[-1]['tcaa']:+.1f}", flush=True)
    name = "baselines.json" if not args.only else "baselines_subset.json"
    dump({"anystep": rows, "codestop": cs}, out_dir(args.out_dir, "nested_cv") / name)
