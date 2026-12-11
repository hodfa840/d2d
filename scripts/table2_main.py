"""Table 2: deployment performance across the 16 model/benchmark settings (main protocol).

Columns and how they are computed (all in pp):
  Any-step AA     in-sample velocity rule (v_s below its 5th percentile at a step s >= 2), delta-method SE
  Entropy AA/TCAA entropy rule at the Youden-optimal threshold on all chains (upper bound for the rule);
                  AA: thresholds at percentiles 1-98 of step_entropies; TCAA: 200 percentiles of the steps'
                  mean_entropy (the two code paths behind the paper's columns);
                  SE: delta method (AA), two-sample SE of the saved fraction (TCAA)
  D2D-LogReg      logistic regression on the 11-column step matrix; 5-fold StratifiedKFold (seed 42),
                  tau tuned on each validation fold (max AA), TCAA at that tau; SE = SD(folds)/sqrt(5)
  D2D-Inv         same without s and s/T, length-decile sample weights
  D2D-Causal      causal transformer, same folds and tau rule (GPU recommended; see below)
  CoDE-Stop       TCAA of the degeneration rule; needs the probe files of scripts/pipeline/codestop_probe.py
                  (GPU) in --codestop-dir; tau maximizes AA on the training folds

Data versions: for Qwen3-8B (GSM8K, ARC-C, GPQA-Diamond) and R1-Distill-Llama-8B (MATH-Hard, GSM8K) the paper's
D2D-LogReg / D2D-Inv / D2D-Causal cells were computed on the chains before the hidden-state pass added v_s, c_s and
e_s (so these features were 0 for those settings); the script therefore reads trajectories_pre_hidden/ for those
five D2D columns (--no-pre-hidden to use the main files). Baseline columns and all other scripts use the main files.

D2D-Causal uses the global torch/numpy RNGs, seeded once (42) before the first setting, as in the run behind
the paper; its numbers therefore depend on running the settings in order and on the hardware.
--only runs a subset (the LogReg/Inv/baseline columns do not depend on the other settings).

Runtime: about 10 min on CPU without D2D-Causal (--no-causal); with D2D-Causal about 2-3 h on one GPU.

Usage:
  python scripts/table2_main.py [--no-causal] [--only "DS-Math MATH-H"] [--codestop-dir outputs/codestop]
Output: <out-dir>/table2/table2_main.json and table2_body.tex
"""
import math

import numpy as np

from _common import parser, dump

from d2d.baselines import any_step, entropy_youden, entropy_youden_pct, load_probes, codestop_main, CODESTOP_FILES
from d2d.data import (list_settings, load_records, setting_file, MODEL_NAMES, BENCH_NAMES, HOLDOUT,
                      PRE_HIDDEN, data_dir)
from d2d.features import F11_INV
from d2d.paths import out_dir
from d2d.protocol_main import run_logreg_cv

SQ5 = math.sqrt(5)


def r0(x):
    """Round half away from zero."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def num(x):
    """Signed integer; one decimal when it rounds to 0, so the sign stays visible."""
    return f"{'+' if x > 0 else '-'}{abs(r0(x))}" if r0(x) != 0 else f"{x:+.1f}"


def cell(x, se=None, star=""):
    if x is None:
        return "---"
    return f"${num(x)}{star}$" + (rf"\pmse{{{r0(se)}}}" if se is not None else "")


def run(model, bench, records, causal, cs_dirs, d2d_records=None):
    """Baseline columns on ``records``; D2D columns on ``d2d_records`` (default: the same chains)."""
    n_corr = sum(bool(r["correct"]) for r in records)
    d2d_records = records if d2d_records is None else d2d_records
    print(f"\n{model} {bench}: n={len(records)} correct={n_corr}"
          + ("" if d2d_records is records else " (D2D columns on the pre-hidden-state chains)"), flush=True)
    row = {"model": model, "bench": bench, "n": len(records), "n_correct": n_corr,
           "d2d_data": "main" if d2d_records is records else "pre_hidden"}
    aa, tpr, fpr, se = any_step(records)
    row["anystep"] = {"aa": 100 * aa, "aa_se": 100 * se, "tpr": 100 * tpr, "fpr": 100 * fpr}
    e = entropy_youden(records)             # TCAA column
    row["entropy"] = None if e is None else {k: (100 * v if k in ("aa", "tcaa", "tpr", "fpr", "aa_se", "tcaa_se")
                                                 else v) for k, v in e.items()}
    ea = entropy_youden_pct(records)        # AA column
    if row["entropy"] is not None and ea is not None:
        row["entropy"]["tcaa_rule_aa"] = row["entropy"]["aa"]
        # The printed SE of the AA cell is the delta-method SE at the TCAA rule's operating point (kept as "aa_se");
        # the SE at the AA rule's own operating point is stored as "aa_se_own".
        row["entropy"].update({"aa": 100 * ea["aa"], "aa_se_own": 100 * ea["aa_se"], "aa_tpr": 100 * ea["tpr"],
                               "aa_fpr": 100 * ea["fpr"], "aa_pct": ea["pct"]})
    for key, kw in (("d2d_logreg", {}), ("d2d_inv", {"feat_indices": F11_INV, "use_iw": True})):
        tc, a, sd, folds = run_logreg_cv(d2d_records, **kw)
        row[key] = {"aa": 100 * a, "tcaa": 100 * tc, "tcaa_sd": 100 * sd, "tcaa_se": 100 * sd / SQ5, "folds": folds}
    if causal and any(len(r.get("steps", [])) > 0 for r in d2d_records):
        from d2d.causal import run_causal_cv_main
        tc, a, sd, folds = run_causal_cv_main(d2d_records)
        row["d2d_causal"] = {"aa": 100 * a, "tcaa": 100 * tc, "tcaa_sd": 100 * sd, "tcaa_se": 100 * sd / SQ5,
                             "folds": folds}
    probes = load_probes((model, bench), cs_dirs)
    if probes is not None:
        row["codestop"] = codestop_main(probes)
        row["codestop"]["tcaa_se"] = row["codestop"]["tcaa_std"] / SQ5
    elif (model, bench) in CODESTOP_FILES:
        print("  CoDE-Stop: probe file not found (run scripts/pipeline/codestop_probe.py)", flush=True)
    g = lambda k, m: row[k][m] if row.get(k) else float("nan")
    print(f"  any-step {g('anystep', 'aa'):+.1f} | entropy {g('entropy', 'aa'):+.1f}/{g('entropy', 'tcaa'):+.1f} | "
          f"LogReg {g('d2d_logreg', 'aa'):+.1f}/{g('d2d_logreg', 'tcaa'):+.1f} | "
          f"Inv {g('d2d_inv', 'aa'):+.1f}/{g('d2d_inv', 'tcaa'):+.1f} | "
          f"Causal {g('d2d_causal', 'aa'):+.1f}/{g('d2d_causal', 'tcaa'):+.1f} | "
          f"CoDE-Stop {row['codestop']['tcaa_mean'] if row.get('codestop') else float('nan'):+.1f}", flush=True)
    return row


def latex(rows):
    lines = ["% Table 2 body (main protocol), generated by scripts/table2_main.py"]
    for r in rows:
        bench = BENCH_NAMES[r["bench"]].replace("GPQA-Diamond", "GPQA-Diam") + \
            (r"$^\diamond$" if (r["model"], r["bench"]) in HOLDOUT else "")
        a = r["anystep"]
        any_c = cell(a["aa"], a["aa_se"], star="^{*}" if a["aa"] <= 0 else "")
        e = r.get("entropy") or {}
        cols = [any_c, cell(e.get("aa"), e.get("aa_se")), cell(e.get("tcaa"), e.get("tcaa_se"))]
        for k in ("d2d_logreg", "d2d_inv", "d2d_causal"):
            m = r.get(k)
            cols += [cell(m["aa"]), cell(m["tcaa"], m["tcaa_se"])] if m else ["---", "---"]
        cs = r.get("codestop")
        cols.append(cell(cs["tcaa_mean"], cs["tcaa_se"]) if cs else "---")
        lines.append(f"  {MODEL_NAMES[r['model']]} & {bench} & " + " & ".join(cols) + r" \\")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--no-causal", action="store_true", help="skip D2D-Causal")
    ap.add_argument("--no-pre-hidden", action="store_true",
                    help="use the main files also for the D2D columns of the five pre-hidden-state settings")
    ap.add_argument("--only", default="", help="comma-separated substrings of 'model bench'")
    ap.add_argument("--codestop-dir", default=None,
                    help="directory with <stem>_probes.json (default: <out-dir>/codestop, then <data-dir>/codestop)")
    args = ap.parse_args()
    import torch
    torch.manual_seed(42)
    np.random.seed(42)
    cs_dirs = [args.codestop_dir, out_dir(args.out_dir) / "codestop", data_dir(args.data_dir) / "codestop"]
    rows = []
    for m, b, p in list_settings(args.data_dir):
        if args.only and not any(o.strip() in f"{m} {b}" for o in args.only.split(",")):
            continue
        pre = None
        if (m, b) in PRE_HIDDEN and not args.no_pre_hidden:
            pre = load_records(setting_file(m, b, args.data_dir, pre_hidden=True))
        rows.append(run(m, b, load_records(p), not args.no_causal, cs_dirs, pre))
    od = out_dir(args.out_dir, "table2")
    dump(rows, od / ("table2_main.json" if not args.only else "table2_main_subset.json"))
    (od / "table2_body.tex").write_text(latex(rows))
    print("wrote", od / "table2_body.tex")
