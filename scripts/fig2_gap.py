"""Figure 2: the actionability gap of position-independent rules (primary set, DS-Math-7B-RL / MATH-Hard, n = 2,000).

(A) AbortAdvantage of the any-step rule and of the 3-step window rule as a function of the velocity
    percentile threshold (3rd-29th percentile of all v_s); the dashed line marks D2D's AA.
(B) Distribution of the longest run of consecutive low-velocity steps (v_s below its 5th percentile) for
    wrong and correct chains (log scale).
Both panels are computed from the data. The D2D reference value is read from Table 1's output
(``table1.json``, 11-column D2D-LogReg, the model behind the figure's label) or given with --d2d-aa.

CPU only, under a minute.

Usage:
  python scripts/fig2_gap.py [--d2d-aa 35.9]
Output: <out-dir>/figures/fig2_actionability_gap.pdf
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MultipleLocator, FormatStrFormatter

from _common import parser

from d2d.data import load_primary
from d2d.paths import out_dir

ap = parser(__doc__)
ap.add_argument("--d2d-aa", type=float, default=None, help="AA of D2D (pp) for the reference line")
args = ap.parse_args()


def d2d_reference(args):
    if args.d2d_aa is not None:
        return args.d2d_aa
    p = out_dir(args.out_dir, "table1") / "table1.json"
    if not p.exists():
        raise SystemExit("run scripts/table1_ablation.py first, or pass --d2d-aa")
    return json.load(open(p))["d2d11"]["aa"]


C = {
    'd2d':      '#0F766E',
    'd2d_var':  '#5EEAD4',
    'baseline': '#9CA3AF',
    'wrong':    '#DC2626',
    'correct':  '#2563EB',
    'accent':   '#F59E0B',
    'lt_gray':  '#E5E7EB',
}

chains = load_primary(2000, args.data_dir)

correct_chains = [c for c in chains if c.get("correct")]
wrong_chains   = [c for c in chains if not c.get("correct")]

print(f"n={len(chains)}: correct={len(correct_chains)}, wrong={len(wrong_chains)}")

all_v = [s["v_s"] for c in chains for s in c.get("steps", []) if s.get("v_s") is not None]
percentiles = list(range(3, 31, 2))  # up to 30th pct


def aa_at_pct(pct, window=None):
    thresh = np.percentile(all_v, pct)
    tp = fp = 0
    for c in wrong_chains:
        vs = [s["v_s"] for s in c.get("steps", []) if s.get("v_s") is not None]
        if window is None:
            hit = any(v < thresh for v in vs)
        else:
            hit = any(
                sum(v < thresh for v in vs[i:i+window]) == window
                for i in range(max(1, len(vs) - window + 1))
            )
        if hit:
            tp += 1
    for c in correct_chains:
        vs = [s["v_s"] for s in c.get("steps", []) if s.get("v_s") is not None]
        if window is None:
            hit = any(v < thresh for v in vs)
        else:
            hit = any(
                sum(v < thresh for v in vs[i:i+window]) == window
                for i in range(max(1, len(vs) - window + 1))
            )
        if hit:
            fp += 1
    tpr = tp / len(wrong_chains) if wrong_chains else 0
    fpr = fp / len(correct_chains) if correct_chains else 0
    return (tpr - fpr) * 100


def max_consec_low(chain, pct=5):
    vs = [s["v_s"] for s in chain.get("steps", []) if s.get("v_s") is not None]
    if not vs:
        return 0
    thresh = np.percentile(all_v, pct)
    best = cur = 0
    for v in vs:
        cur = cur + 1 if v < thresh else 0
        best = max(best, cur)
    return best


# --- Fonts: sizes are final printed sizes (figure is placed at 100% scale) ---
FS_TICK, FS_LABEL, FS_TITLE, FS_SMALL = 7.5, 8.0, 8.5, 7.0
plt.rcParams.update({
    'font.family':        'DejaVu Sans',
    'font.size':          FS_LABEL,
    'axes.labelsize':     FS_LABEL,
    'axes.titlesize':     FS_TITLE,
    'legend.fontsize':    FS_SMALL,
    'xtick.labelsize':    FS_TICK,
    'ytick.labelsize':    FS_TICK,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.alpha':         0.22,
    'grid.linewidth':     0.5,
    'axes.linewidth':     0.7,
    'xtick.major.width':  0.7,
    'ytick.major.width':  0.7,
    'xtick.minor.width':  0.5,
    'ytick.minor.width':  0.5,
    'xtick.major.size':   3.0,
    'ytick.major.size':   3.0,
    'xtick.minor.size':   1.8,
    'ytick.minor.size':   1.8,
    'xtick.major.pad':    2.0,
    'ytick.major.pad':    2.0,
    'axes.labelpad':      2.5,
    'figure.dpi':         200,
    'pdf.fonttype':       42,
    'ps.fonttype':        42,
})

# Exactly \columnwidth wide (3.3 in); saved without bbox cropping so the PDF is
# placed at 1:1 scale by \includegraphics[width=\columnwidth]. Axes are placed in
# inches so tick labels, axis labels and titles fit inside the 3.3 in page box.
FIG_W, FIG_H = 3.30, 2.20
AX_BOTTOM, AX_H = 0.40, 1.56          # inches
A_LEFT, A_W = 0.47, 0.98
B_LEFT = 1.95
B_W = FIG_W - B_LEFT - 0.06
fig = plt.figure(figsize=(FIG_W, FIG_H))
ax_aa  = fig.add_axes([A_LEFT / FIG_W, AX_BOTTOM / FIG_H, A_W / FIG_W, AX_H / FIG_H])
ax_run = fig.add_axes([B_LEFT / FIG_W, AX_BOTTOM / FIG_H, B_W / FIG_W, AX_H / FIG_H])
# Centre of each panel's full column (y-label + axes), in that axes' x-fraction;
# used for titles/x-labels that are wider than the axes themselves.
A_COL_C = (0.5 * (0.0 + A_LEFT + A_W) - A_LEFT) / A_W
B_COL_C = (0.5 * (1.50 + FIG_W) - B_LEFT) / B_W

# --- Panel A: AA vs velocity percentile ---
print("Computing AA curves...")
aa_any    = [aa_at_pct(p)           for p in percentiles]
aa_w3v25  = [aa_at_pct(p, window=3) for p in percentiles]
d2d_val   = d2d_reference(args)

ax_aa.plot(percentiles, aa_any,   color=C['baseline'], ls='--', lw=1.2,
           label="Any-step", zorder=3)
ax_aa.plot(percentiles, aa_w3v25, color=C['accent'],   ls='-',  lw=1.4,
           label="Window=3", zorder=3)

ax_aa.axhline(0, color='#374151', lw=0.8, ls=':', zorder=2)

bl_all = aa_any + aa_w3v25
y_lo = min(bl_all) - 3
y_hi = max(bl_all) + 4
ax_aa.set_ylim(y_lo, y_hi)

# D2D reference: dashed line at top of axes; label just inside
ax_aa.axhline(y_hi, color=C['d2d'], lw=1.3, ls='--', zorder=4, alpha=0.85,
              clip_on=False)
ax_aa.text(percentiles[0] + 0.5, y_hi - (y_hi - y_lo) * 0.05,
           f"D2D +{d2d_val:.0f}%↑",
           ha='left', va='top', fontsize=FS_SMALL, color=C['d2d'])

ax_aa.set_xlabel("Velocity pct. threshold")
ax_aa.set_ylabel("AbortAdvantage (%)")
ax_aa.set_title("(A) AA vs. threshold", pad=3, x=A_COL_C)
ax_aa.legend(frameon=False, loc='lower left', handlelength=1.6,
             borderaxespad=0.2, labelspacing=0.3, handletextpad=0.5)
ax_aa.set_xlim(percentiles[0], percentiles[-1])
ax_aa.set_xticks(range(5, 31, 5))
# Same y tick values/format as the submitted figure (step 2.5, one decimal).
ax_aa.yaxis.set_major_locator(MultipleLocator(2.5))
ax_aa.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# --- Panel B: Run-length histogram ---
print("Computing histograms...")
run_correct = [max_consec_low(c) for c in correct_chains]
run_wrong   = [max_consec_low(c) for c in wrong_chains]

CLIP = 10
bins = np.arange(-0.5, CLIP + 1.5, 1)
run_correct_c = [min(r, CLIP) for r in run_correct]
run_wrong_c   = [min(r, CLIP) for r in run_wrong]

w_wrong   = np.ones(len(run_wrong_c))   / len(run_wrong_c)
w_correct = np.ones(len(run_correct_c)) / len(run_correct_c)

bin_centers = np.arange(0, CLIP + 1)
wh, _ = np.histogram(run_wrong_c,   bins=bins, weights=w_wrong)
ch, _ = np.histogram(run_correct_c, bins=bins, weights=w_correct)

bar_width = 0.38
ax_run.bar(bin_centers - bar_width/2, wh, width=bar_width,
           color=C['wrong'],   alpha=0.80, label=f"Wrong ($n$={len(wrong_chains):,})",
           zorder=3)
ax_run.bar(bin_centers + bar_width/2, ch, width=bar_width,
           color=C['correct'], alpha=0.80, label=f"Correct ($n$={len(correct_chains):,})",
           zorder=3)

# W=3 cutoff line with shaded region
ax_run.axvline(2.5, color=C['accent'], lw=1.1, ls='--', zorder=4)
ax_run.axvspan(2.5, CLIP + 0.8, alpha=0.08, color=C['accent'], zorder=1)
ax_run.set_yscale("log")

ax_run.text(0.42, 0.55, "W=3\nfires →", fontsize=FS_SMALL, color=C['accent'],
            va='center', ha='left', transform=ax_run.transAxes)

ax_run.set_xlabel("Max consec. low-vel. steps")
ax_run.xaxis.set_label_coords(0.45, -0.125)
ax_run.set_ylabel("Fraction of chains (log)")
ax_run.set_title(f"(B) Run-length dist. ($n$={len(chains):,})", pad=3, x=B_COL_C)
# Legend kept in the upper-right corner, right of the W=3 line.
ax_run.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.045, 1.03),
              fontsize=6.5, handlelength=0.8, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.1, borderpad=0.2)
ax_run.set_xlim(-0.7, CLIP + 0.7)
# X-axis fix: label every other bin (0, 2, ..., 8, >=10); odd bins get minor ticks.
major = list(range(0, CLIP + 1, 2))
ax_run.xaxis.set_major_locator(FixedLocator(major))
ax_run.xaxis.set_minor_locator(FixedLocator([i for i in range(CLIP) if i % 2]))
ax_run.set_xticklabels([str(i) for i in major[:-1]] + [f"≥{CLIP}"])
ax_run.grid(False, axis='x', which='minor')

print("AA any-step :", [round(v, 4) for v in aa_any])
print("AA window=3 :", [round(v, 4) for v in aa_w3v25])
print("D2D AA      :", round(d2d_val, 4))
print("hist wrong  :", [round(v, 6) for v in wh])
print("hist correct:", [round(v, 6) for v in ch])

out = out_dir(args.out_dir, "figures") / "fig2_actionability_gap.pdf"
fig.savefig(str(out), dpi=200)
plt.close(fig)
print(f"Saved: {out}")
