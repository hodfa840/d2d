"""Supplement R, Table S13: Table 2 under nested threshold selection (LaTeX body + console table).

Reads (from <out-dir>/nested_cv/):
  results.json           scripts/nested_cv.py         entropy rule, D2D-LogReg, D2D-Inv (and PCE)
  causal_results.json    scripts/nested_causal.py     D2D-Causal (or causal_parts/*.json)
  baselines.json         scripts/nested_baselines.py  any-step (fixed direction) and CoDE-Stop
Columns: any-step AA | entropy AA, TCAA | D2D-LogReg AA, TCAA | D2D-Inv AA, TCAA | D2D-Causal AA, TCAA |
CoDE-Stop TCAA. AA uses the tau maximizing inner AA, TCAA the tau maximizing inner TCAA. Bold/underline:
best/second-best TCAA per row among entropy, D2D-LogReg, D2D-Inv and D2D-Causal. Missing inputs print as TBD.

Usage:
  python scripts/supp_r_table.py
Output: <out-dir>/nested_cv/tab_nested_body.tex
"""
import json
import math

import numpy as np

from _common import parser

from d2d.baselines import CODESTOP_FILES
from d2d.data import SETTINGS, MODEL_NAMES, BENCH_NAMES, HOLDOUT
from d2d.paths import out_dir

TK = "tcaa"            # TCAA at its own (TCAA-optimal) tau
TBD = r"\textcolor{red}{TBD}"


def r0(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def num0(x):
    """Signed integer; one decimal when it rounds to 0, so the sign stays visible."""
    if r0(x) != 0:
        return f"{'+' if x > 0 else '-'}{abs(r0(x))}"
    s = f"{abs(x):.1f}"
    return s if s == "0.0" else ("+" if x > 0 else "-") + s


def load(p):
    return json.load(open(p)) if p.exists() else None


def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    nd = out_dir(args.out_dir, "nested_cv")
    R = {(r["model"], r["bench"]): r for r in (load(nd / "results.json") or [])}
    C = {(r["model"], r["bench"]): r for r in (load(nd / "causal_results.json") or [])}
    if (nd / "causal_parts").is_dir():
        for p in sorted((nd / "causal_parts").glob("*.json")):
            r = json.load(open(p))
            C.setdefault((r["model"], r["bench"]), r)
    B = load(nd / "baselines.json") or {"anystep": [], "codestop": []}
    ANY = {(r["model"], r["bench"]): r["v_paper_dir"] for r in B["anystep"]}
    CS = {(r["model"], r["bench"]): r[TK] for r in B["codestop"]}
    for s in list(C):
        if s in R and C[s].get("n") != R[s]["n"]:
            print(f"WARNING: causal {s} has n={C[s].get('n')}, results.json n={R[s]['n']}; not used")
            C.pop(s)

    groups = {}
    for s in SETTINGS:
        groups[s[0]] = groups.get(s[0], 0) + 1
    lines, prev, table = [], None, []
    for s in SETTINGS:
        if s not in R:
            continue
        val = lambda s_, k, m: R[s_][k][m]
        tc = {k: val(s, k, TK) for k in ("ent", "d2d", "inv")}
        if s in C:
            tc["caus"] = C[s]["causal"][TK]
        rank = sorted(tc, key=tc.get, reverse=True)

        def cell(k, metric):
            if k == "caus":
                if s not in C:
                    return TBD
                x = C[s]["causal"][TK if metric == "tcaa" else "aa"]
            else:
                x = val(s, k, TK if metric == "tcaa" else "aa")
            v = num0(x)
            if metric == "tcaa" and k == rank[0]:
                return rf"$\mathbf{{{v}}}$"
            if metric == "tcaa" and len(rank) > 1 and k == rank[1]:
                return rf"$\underline{{{v}}}$"
            return f"${v}$"

        if s[0] != prev and prev is not None:
            lines.append(r"\grouprule")
        head = rf"  \multirow{{{groups[s[0]]}}}{{*}}{{\textit{{{MODEL_NAMES[s[0]]}}}}}" if s[0] != prev else "  "
        prev = s[0]
        bench = BENCH_NAMES[s[1]].replace("GPQA-Diamond", "GPQA-Diam") + (r"$^\diamond$" if s in HOLDOUT else "")
        if s in ANY:
            a = ANY[s]["aa"]
            any_cell = f"${num0(a)}^{{*}}$" if a <= 0 else f"${num0(a)}$"
        else:
            any_cell = TBD
        cs = (f"${num0(CS[s])}$" if s in CS else TBD) if s in CODESTOP_FILES else "---"
        lines.append(f"{head} & {bench} & {any_cell} & {cell('ent', 'aa')} & {cell('ent', 'tcaa')} & "
                     f"{cell('d2d', 'aa')} & {cell('d2d', 'tcaa')} & {cell('inv', 'aa')} & {cell('inv', 'tcaa')} & "
                     f"{cell('caus', 'aa')} & {cell('caus', 'tcaa')} & {cs} \\\\")
        table.append([f"{s[0]}/{s[1]}", ANY.get(s, {}).get("aa", np.nan), val(s, "ent", "aa"), val(s, "ent", TK),
                      val(s, "d2d", "aa"), val(s, "d2d", TK), val(s, "inv", "aa"), val(s, "inv", TK),
                      C[s]["causal"]["aa"] if s in C else np.nan, C[s]["causal"][TK] if s in C else np.nan,
                      CS.get(s, np.nan)])
    lines.append(r"\midrule")
    arr = np.array([t[1:] for t in table], dtype=float)
    cs_rows = np.array([s in CODESTOP_FILES for s in SETTINGS if s in R])
    for lab, fn in (("Mean", np.mean), ("Median", np.median)):
        cells = []
        for j in range(arr.shape[1] - 1):
            col = arr[:, j]
            cells.append(f"${num0(fn(col))}$" if not np.isnan(col).any() else TBD)
        cs_col = arr[cs_rows, -1]
        cells.append(f"${num0(fn(cs_col))}^\\dagger$" if len(cs_col) and not np.isnan(cs_col).any() else TBD)
        lines.append(rf"\multicolumn{{2}}{{l}}{{\textbf{{{lab}}} ({len(table)})}} & " + " & ".join(cells) + r" \\")
    hdr = ["% Supplement R (Table S13) body, generated by scripts/supp_r_table.py.",
           "% Nested threshold selection: question-grouped 5-fold outer CV, tau from inner OOF / training chains,",
           "% 3 seeds x 5 outer folds. TCAA at its own (TCAA-optimal) tau."]
    (nd / "tab_nested_body.tex").write_text("\n".join(hdr + lines) + "\n")
    print("wrote", nd / "tab_nested_body.tex")
    cols = ["setting", "any", "entAA", "entTC", "d2dAA", "d2dTC", "invAA", "invTC", "causAA", "causTC", "CoDE"]
    print("  ".join(f"{c:>9s}" if i else f"{c:22s}" for i, c in enumerate(cols)))
    for t in table:
        print(f"{t[0]:22s}  " + "  ".join(f"{x:+9.1f}" for x in t[1:]))


if __name__ == "__main__":
    main()
