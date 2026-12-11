"""Figure 3: D2D results on MATH-Hard (DS-Math-7B-RL, primary set, n = 2,000).

(A) Abort operating points (FPR on correct chains, TPR on wrong chains); labels give AA = TPR - FPR.
    Any-step (v_s below its 5th percentile), Window=3 (3 consecutive steps below the 25th percentile) and
    Entropy (step entropy above its 85th percentile) are in-sample rules on all chains. D2D-LogReg
    (8 features) is the main-protocol CV operating point (5-fold StratifiedKFold, mean TPR / FPR at the
    validation-tuned tau). D2D-Causal uses 5-fold StratifiedKFold (shuffle, seed 42), inputs standardized on
    the training chains and tau tuned over arange(0.3, 0.95, 0.05) on the scored fold, as in the run behind
    the figure; GPU nondeterminism moves this point by 1-3 pp.
(B) Standardized logistic-regression coefficients of the 8-feature D2D-LogReg on DS-Math-7B-RL / GSM8K
    (mean +- SD over 5 StratifiedKFold folds, seed 42).

D2D-Causal trains a small transformer (about 2 min on a GPU, longer on CPU); --causal-point FPR TPR skips it.

Usage:
  python scripts/fig3_results.py [--causal-point 23.6 71.2]
Output: <out-dir>/figures/fig3_results.pdf
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from _common import parser

from d2d.baselines import any_step, window_rule, entropy_pct_rule
from d2d.data import load_primary, load_setting
from d2d.features import step_matrix, F11_D2D8
from d2d.paths import out_dir
from d2d.protocol_main import run_logreg_cv

ap = parser(__doc__)
ap.add_argument("--causal-point", type=float, nargs=2, metavar=("FPR", "TPR"), default=None,
                help="use this D2D-Causal operating point (pp) instead of training the model")
args = ap.parse_args()


def gsm8k_coefficients(records):
    """Fold mean and SD of the standardized coefficients of the 8-feature D2D-LogReg."""
    X, y, cids, _, _ = step_matrix(records)
    X = X[:, F11_D2D8]
    chain_y = np.array([int(r["correct"]) for r in records])
    coefs = []
    for tr_ch, _ in StratifiedKFold(5, shuffle=True, random_state=42).split(np.arange(len(records)), chain_y):
        tr = np.isin(cids, tr_ch)
        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
        clf.fit(StandardScaler().fit_transform(X[tr]), y[tr])
        coefs.append(clf.coef_[0])
    return np.mean(coefs, axis=0), np.std(coefs, axis=0)


def mean_point(folds):
    return (100 * float(np.mean([f["fpr"] for f in folds])), 100 * float(np.mean([f["tpr"] for f in folds])))


recs = load_primary(2000, args.data_dir)
P = {}
_, t, f, _ = any_step(recs); P["anystep"] = (100 * f, 100 * t)
_, t, f = window_rule(recs, v_pct=25, win=3); P["window3"] = (100 * f, 100 * t)
_, t, f = entropy_pct_rule(recs, h_pct=85); P["entropy"] = (100 * f, 100 * t)
P["logreg"] = mean_point(run_logreg_cv(recs, feat_indices=F11_D2D8)[3])
if args.causal_point:
    P["causal"] = tuple(args.causal_point)
else:
    import torch
    from d2d.causal import run_causal_cv_standardized
    torch.manual_seed(42); np.random.seed(42)
    f = np.array(run_causal_cv_standardized(recs, grouped=False, seed=42))
    P["causal"] = (100 * f[:, 2].mean(), 100 * f[:, 1].mean())

# Colour palette
C_TEAL  = "#009BA5"
C_RED   = "#D55E00"   # vermilion - Any-step / abort signal
C_ORG   = "#E69F00"   # orange - Window=3
C_GRN   = "#009E73"   # green - D2D-LogReg / predicts correct
C_BLUE  = "#0072B2"   # blue - D2D-Causal
C_PINK  = "#CC79A7"   # pink - Entropy
C_GREY  = "#999999"

FS      = 8.0    # ticks, axis labels, annotations (printed size)
FS_T    = 8.0    # panel titles
plt.rcParams.update({
    'font.family':        'DejaVu Sans',
    'font.size':          FS,
    'axes.labelsize':     FS,
    'axes.titlesize':     FS_T,
    'xtick.labelsize':    FS,
    'ytick.labelsize':    FS,
    'axes.linewidth':     0.7,
    'xtick.major.width':  0.7,
    'ytick.major.width':  0.7,
    'xtick.minor.width':  0.5,
    'xtick.major.size':   3.0,
    'ytick.major.size':   3.0,
    'xtick.minor.size':   1.8,
    'xtick.major.pad':    2.0,
    'ytick.major.pad':    2.0,
    'axes.labelpad':      2.5,
    'pdf.fonttype':       42,
    'ps.fonttype':        42,
})

# ---- Layout in inches (figure is exactly \columnwidth = 3.3 in wide) ----------
FIG_W, FIG_H = 3.30, 2.95
A_LEFT, A_W, A_BOT, A_TOP = 0.49, 1.01, 0.56, 0.22      # A_TOP = gap above axes
B_W, B_RIGHT, B_BOT, B_TOP = 0.74, 0.06, 0.50, 0.70
B_LEFT = FIG_W - B_RIGHT - B_W

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax_b = fig.add_axes([A_LEFT / FIG_W, A_BOT / FIG_H,
                     A_W / FIG_W, (FIG_H - A_BOT - A_TOP) / FIG_H])
ax_c = fig.add_axes([B_LEFT / FIG_W, B_BOT / FIG_H,
                     B_W / FIG_W, (FIG_H - B_BOT - B_TOP) / FIG_H])

# ── Panel A — Abort operating points (TPR_wrong vs FPR_correct) ──────────────
MS = 0.5   # marker-area scale
roc_points = [
    ("Any-step",   P["anystep"][0],  P["anystep"][1],  C_RED,  "o",  80),
    ("Window=3",   P["window3"][0],  P["window3"][1],  C_ORG,  "s",  80),
    ("D2D-LogReg", P["logreg"][0],   P["logreg"][1],   C_GRN,  "^", 110),
    ("D2D-Causal", P["causal"][0],   P["causal"][1],   C_BLUE, "D",  90),
    ("Entropy",    P["entropy"][0],  P["entropy"][1],  C_PINK, "P",  90),
]
LR_FPR, LR_TPR = P["logreg"]
X_MAX = 52
Y_MAX = 80          # shading / tick range as in the original
Y_TOP = 92          # axis top: headroom for the labels of the top two points
diag = np.linspace(0, X_MAX, 200)
ax_b.plot(diag, diag, color=C_GREY, lw=0.8, ls="--", zorder=1)
ax_b.fill_between(diag, diag, Y_MAX, alpha=0.12, color=C_GRN, lw=0)
ax_b.fill_between(diag, 0, diag, alpha=0.12, color=C_RED, lw=0)

for name, fpr, tpr, col, marker, sz in roc_points:
    ax_b.scatter([fpr], [tpr], color=col, marker=marker, s=sz * MS, zorder=4,
                 edgecolors="white", linewidth=0.5)

_arr = dict(arrowstyle="-", lw=0.5, color="#aaaaaa", shrinkA=0, shrinkB=3)

as_fpr, as_tpr = P["anystep"]
w3_fpr, w3_tpr = P["window3"]
causal_fpr, causal_tpr = P["causal"]
ent_fpr, ent_tpr = P["entropy"]
lab = lambda k: f"({P[k][1] - P[k][0]:+.0f}%)" if k != "anystep" else f"({P[k][1] - P[k][0]:+.1f}%)"
# Point labels give AA = TPR - FPR.
# Any-step — to the right of the marker, inside the harmful wedge
ax_b.annotate("Any-step\n" + lab("anystep"), xy=(as_fpr, as_tpr),
              xytext=(16.5, as_tpr - 3.0),
              fontsize=FS, ha="left", va="bottom", color=C_RED, arrowprops=_arr)
# Window=3 — to the right of the marker
ax_b.annotate("Window=3\n" + lab("window3"), xy=(w3_fpr, w3_tpr),
              xytext=(0.5, w3_tpr + 4.5),
              fontsize=FS, ha="left", va="bottom", color=C_ORG, arrowprops=None)
# D2D-LogReg — below-left with leader line
ax_b.annotate("D2D-LogReg\n" + lab("logreg"), xy=(LR_FPR, LR_TPR),
              xytext=(0.5, LR_TPR - 4.5), fontsize=FS, ha="left", va="top",
              color=C_GRN, arrowprops=_arr)
# D2D-Causal — above the marker (headroom from Y_TOP)
ax_b.annotate("D2D-Causal\n" + lab("causal"), xy=(causal_fpr, causal_tpr),
              xytext=(0.5, Y_TOP - 0.5),
              fontsize=FS, ha="left", va="top",
              color=C_BLUE, arrowprops=_arr)
# Entropy — below-left of marker with leader line
ax_b.annotate("Entropy\n" + lab("entropy"), xy=(ent_fpr, ent_tpr),
              xytext=(51.5, ent_tpr - 5),
              fontsize=FS, ha="right", va="top",
              color=C_PINK, arrowprops=_arr)

# Region labels
ax_b.text(1.0, 62, "useful",  fontsize=FS, color=C_GRN, fontstyle="italic",
          va="center", alpha=0.8)
ax_b.text(51.5, 23.0, "harmful", fontsize=FS, color=C_RED, fontstyle="italic",
          va="center", ha="right", alpha=0.8)

ax_b.set_xlabel("FPR$_{\\rm correct}$ — correct\nchains aborted (%)",
                linespacing=1.05)
ax_b.set_ylabel("TPR$_{\\rm wrong}$ — wrong\nchains aborted (%)",
                linespacing=1.05)
ax_b.set_xlim(-1.5, X_MAX)
ax_b.set_ylim(-2, Y_TOP)
ax_b.set_xticks([0, 20, 40])
ax_b.set_yticks([0, 20, 40, 60, 80])
ax_b.grid(True, alpha=0.20, lw=0.5)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# ── Panel B — feature importances (8-feat model) ─────────────────────────────
feat_names_ordered = [
    r"velocity $v_s$",
    r"coherence $c_s$",
    r"inconsistency $e_s$",
    r"entropy $H_s$",
    r"step index $s$",
    r"rel. pos. $s/\hat{T}$",
    r"ent. delta $\Delta H_s$",
    r"ent. variance $\sigma^2_H$",
]
coef_mean, coef_std = gsm8k_coefficients(load_setting("DS-Math", "GSM8K", args.data_dir))

order       = np.argsort(coef_mean)[::-1]
feat_sorted = [feat_names_ordered[i] for i in order]
cm_sorted   = coef_mean[order]
cs_sorted   = coef_std[order]
bar_colors  = [C_GRN if c > 0 else C_RED for c in cm_sorted]

ys = np.arange(len(feat_sorted))
ax_c.barh(ys, cm_sorted, xerr=cs_sorted,
          color=bar_colors, alpha=0.82, height=0.60, zorder=2,
          error_kw=dict(elinewidth=0.6, capsize=1.5, capthick=0.6, ecolor="#555"))
ax_c.axvline(0, color="#555555", lw=0.7, zorder=3)
ax_c.set_yticks(ys)
ax_c.set_yticklabels(feat_sorted)
ax_c.set_ylim(-0.6, len(ys) - 0.4)
ax_c.tick_params(axis="y", length=0, pad=3)
ax_c.xaxis.set_major_locator(FixedLocator([-6, -3, 0]))
ax_c.xaxis.set_minor_locator(FixedLocator([-5, -4, -2, -1, 1]))
ax_c.set_xlim(-6.35, 1.15)
ax_c.set_xlabel("Logistic regression\ncoefficient  (standardized)",
                linespacing=1.05)
# centre the (wide) x-label under the whole panel-B column (labels + bars)
B_COL_L = 1.55                           # inches: left edge of feature names
ax_c.xaxis.label.set_x(((B_COL_L + FIG_W) / 2 - B_LEFT) / B_W)
ax_c.grid(axis="x", alpha=0.20, zorder=0, lw=0.5)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

# Direction cues, right-aligned: one at the zero line, one at the right edge.
x0_frac = (0 - ax_c.get_xlim()[0]) / (ax_c.get_xlim()[1] - ax_c.get_xlim()[0])
ax_c.text(x0_frac, 1.135, r"$\leftarrow$ abort signal", transform=ax_c.transAxes,
          fontsize=FS, color=C_RED, ha="right", va="bottom")
ax_c.text(1.06, 1.015, r"predicts correct $\rightarrow$", transform=ax_c.transAxes,
          fontsize=FS, color=C_GRN, ha="right", va="bottom")

# ── Panel titles, centred over each panel's full column ──────────────────────
fig.text((0 + A_LEFT + A_W) / 2 / FIG_W, 1 - 0.03 / FIG_H,
         "(A) Abort Operating Points", ha="center", va="top", fontsize=FS_T)
fig.text((B_COL_L + FIG_W) / 2 / FIG_W, 1 - 0.03 / FIG_H,
         "(B) Feature Importances\n(GSM8K)", ha="center", va="top",
         fontsize=FS_T, linespacing=1.05)

print("Panel A points (FPR, TPR, AA):")
for name, fpr, tpr, *_ in roc_points:
    print(f"  {name:11s} {fpr:6.2f} {tpr:6.2f} {tpr - fpr:+6.2f}")
print("Panel B coefficients (mean, std):")
for n, m, s in zip(feat_sorted, cm_sorted, cs_sorted):
    print(f"  {n:28s} {m:+.4f} {s:.4f}")

out = out_dir(args.out_dir, "figures") / "fig3_results.pdf"
fig.savefig(str(out), dpi=200)
plt.close(fig)
print(f"Saved: {out}")
