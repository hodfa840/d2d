"""Position-independent baselines.

* any-step rule: abort at the first step s >= 2 whose velocity v_s falls below v_min
  (v_min = 5th percentile of all v_s of the setting; in-sample, as in Table 2 and Table 1).
* 3-step window rule: abort when v_s stays below the 25th percentile for 3 consecutive steps (Figure 3A).
* entropy rule: abort at the first step s >= 2 whose step entropy exceeds tau. Table 2 reports it at the
  Youden-optimal tau chosen on all chains of the setting (an upper bound for the rule): the AA column with
  :func:`entropy_youden_pct` (98 percentile thresholds of ``step_entropies``), the TCAA column with
  :func:`entropy_youden` (200 percentile thresholds of the steps' ``mean_entropy``), as in the runs behind the
  paper; :func:`entropy_pct_rule` is the fixed 85th-percentile variant shown in Figure 3A.
* CoDE-Stop: degeneration score at "Wait" checkpoints, read from the probe files written by
  ``scripts/pipeline/codestop_probe.py`` (GPU); see :func:`codestop_main` and :func:`codestop_nested`.

Each rule function returns (AA, TPR, FPR) as fractions unless stated otherwise.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .metrics import delta_se


def _vs(s, missing):
    v = s.get("v_s")
    return missing if v is None else v


def any_step(records, v_pct=5):
    """Any-step velocity rule. Returns (AA, TPR, FPR, SE) with the delta-method SE of AA."""
    v_all = [s["v_s"] for r in records for s in r.get("steps", []) if s.get("v_s") is not None]
    vmin = np.percentile(v_all, v_pct) if v_all else 0.0
    correct = [r for r in records if r.get("correct", False)]
    wrong = [r for r in records if not r.get("correct", True)]

    def aborted(r):
        return any(_vs(s, 9999) < vmin for i, s in enumerate(r.get("steps", [])) if i >= 2)

    tpr = sum(1 for r in wrong if aborted(r)) / len(wrong)
    fpr = sum(1 for r in correct if aborted(r)) / len(correct)
    return tpr - fpr, tpr, fpr, delta_se(tpr, fpr, len(wrong), len(correct))


def window_rule(records, v_pct=25, win=3):
    v_all = [s["v_s"] for r in records for s in r.get("steps", []) if s.get("v_s") is not None]
    vmin = np.percentile(v_all, v_pct) if v_all else 0.0
    correct = [r for r in records if r.get("correct", False)]
    wrong = [r for r in records if not r.get("correct", True)]

    def aborted(r):
        d = [1 if _vs(s, 9999) < vmin else 0 for i, s in enumerate(r.get("steps", [])) if i >= 1]
        return any(all(d[j:j + win]) for j in range(len(d) - win + 1))

    tpr = sum(1 for r in wrong if aborted(r)) / len(wrong)
    fpr = sum(1 for r in correct if aborted(r)) / len(correct)
    return tpr - fpr, tpr, fpr


def entropy_pct_rule(records, h_pct=85, min_step=2):
    """Abort when a step's mean token entropy exceeds the h_pct percentile of all steps."""
    h_all = [s["mean_entropy"] for r in records for s in r.get("steps", []) if s.get("mean_entropy") is not None]
    if not h_all:
        return 0.0, 0.0, 0.0
    h_thresh = np.percentile(h_all, h_pct)
    correct = [r for r in records if r.get("correct", False)]
    wrong = [r for r in records if not r.get("correct", True)]

    def aborted(r):
        return any((s.get("mean_entropy") if s.get("mean_entropy") is not None else 0.0) > h_thresh
                   for i, s in enumerate(r.get("steps", [])) if i >= min_step)

    tpr = sum(1 for r in wrong if aborted(r)) / len(wrong) if wrong else 0.0
    fpr = sum(1 for r in correct if aborted(r)) / len(correct) if correct else 0.0
    return tpr - fpr, tpr, fpr


# ── entropy rule at the Youden-optimal threshold (Table 2, main protocol) ────
def _entropy_at(records, threshold, min_step=2):
    wrong = [r for r in records if not r.get("correct", True)]
    correct = [r for r in records if r.get("correct", False)]

    def chain_result(r):
        steps = r.get("steps", [])
        T = len(steps)
        for i in range(min_step, T):
            h = steps[i].get("mean_entropy")
            if h is not None and h > threshold:
                return True, (T - i) / T
        return False, 0.0

    w = [chain_result(r) for r in wrong]; c = [chain_result(r) for r in correct]
    tpr, fpr = np.mean([a for a, _ in w]), np.mean([a for a, _ in c])
    fw, fc = np.array([f for _, f in w]), np.array([f for _, f in c])
    return {"aa": float(tpr - fpr), "tcaa": float(fw.mean() - fc.mean()),
            "tpr": float(tpr), "fpr": float(fpr), "threshold": float(threshold),
            "n_wrong": len(wrong), "n_correct": len(correct),
            # SEs shown in Table 2: delta method for AA, two-sample SE of the mean saved fraction for TCAA
            "aa_se": delta_se(tpr, fpr, len(wrong), len(correct)),
            "tcaa_se": float(np.sqrt(fw.var(ddof=1) / len(fw) + fc.var(ddof=1) / len(fc)))}


def entropy_youden(records):
    """Entropy rule at the tau maximizing AA over 200 percentiles (1-99) of the step entropies.

    Returns the metrics dict at that tau (AA and TCAA as fractions) or None if fewer than half of the
    steps carry an entropy."""
    h = [s.get("mean_entropy") for r in records for s in r.get("steps", []) if s.get("mean_entropy") is not None]
    h = [x for x in h if x == x]          # drop NaN entropies (TheoremQA steps without logprobs)
    if not h or len(h) < sum(len(r.get("steps", [])) for r in records) * 0.5:
        return None
    best = None
    for tau in np.unique(np.percentile(np.array(h), np.linspace(1, 99, 200))):
        res = _entropy_at(records, tau)
        if best is None or res["aa"] > best["aa"]:
            best = res
    return best


def entropy_youden_pct(records, pcts=range(1, 99), min_step=2):
    """Entropy rule behind Table 2's Entropy AA column.

    Thresholds are the 1st-98th percentiles of all step entropies H_s (``step_entropies``; missing or NaN
    values count as 0); a chain is aborted when H_s > tau at some step s >= min_step; tau maximizes AA on all
    chains. Returns dict with aa, tpr, fpr, pct and the delta-method SE of AA (fractions)."""
    def clean(h):
        return 0.0 if (h is None or h != h) else h
    hs = [clean(h) for r in records for h in r.get("step_entropies", [])]
    if not hs:
        return None
    correct = [r for r in records if r.get("correct")]
    wrong = [r for r in records if not r.get("correct")]
    best = {"aa": -1.0, "tpr": 0.0, "fpr": 0.0, "pct": 0}
    for pct in pcts:
        thr = float(np.percentile(hs, pct))

        def aborted(r):
            return any(i >= min_step and clean(h) > thr for i, h in enumerate(r.get("step_entropies", [])))
        tpr = sum(1 for r in wrong if aborted(r)) / max(len(wrong), 1)
        fpr = sum(1 for r in correct if aborted(r)) / max(len(correct), 1)
        if tpr - fpr > best["aa"]:
            best = {"aa": tpr - fpr, "tpr": tpr, "fpr": fpr, "pct": pct}
    best["aa_se"] = delta_se(best["tpr"], best["fpr"], len(wrong), len(correct))
    return best


# ── CoDE-Stop (from probe files) ─────────────────────────────────────────────
MIN_CHECKPOINTS = 3
CS_TAU_GRID = np.linspace(0.5, 30, 60)
# Settings where CoDE-Stop applies (>= 1% of chains have 3 "Wait" checkpoints) -> probe file stem.
CODESTOP_FILES = {("R1-Qwen", "MATH-H"): "r1distill_math500", ("R1-Qwen", "ARC-C"): "r1distill_arc",
                  ("R1-Qwen", "HumanEval"): "r1distill_humaneval", ("R1-Qwen", "TheoremQA"): "r1distill_theoremqa",
                  ("R1-Qwen", "MBPP"): "r1distill_mbpp", ("R1-Llama", "MATH-H"): "r1llama_math500",
                  ("R1-Llama", "GSM8K"): "r1llama_gsm8k"}


def load_probes(setting, dirs):
    """Probe records of a CoDE-Stop setting from the first directory holding
    ``<stem>_probes.json`` or ``<stem>_probes.parquet``; None if absent."""
    import json
    from pathlib import Path
    stem = CODESTOP_FILES.get(setting)
    if stem is None:
        return None
    for d in dirs:
        if d is None:
            continue
        p = Path(d) / f"{stem}_probes.json"
        if p.exists():
            return json.load(open(p))
        p = p.with_suffix(".parquet")
        if p.exists():
            import pyarrow.parquet as pq
            return pq.read_table(p).to_pylist()
    return None


def codestop_frac_saved(r, tau):
    """Fraction of tokens saved on one chain; chains with < 3 Wait checkpoints are never aborted."""
    pcs = r.get("prob_checks", [])
    gen_tokens = r.get("gen_tokens", 1)
    if len(pcs) < MIN_CHECKPOINTS:
        return 0.0
    for j, pc in enumerate(pcs):
        if j + 1 < MIN_CHECKPOINTS:
            continue
        if pc.get("degen_score", 0.0) > tau:
            return max(0.0, (gen_tokens - pc.get("stop_token_idx", gen_tokens)) / max(gen_tokens, 1))
    return 0.0


def codestop_metrics(probes, idx, tau):
    """[AA, TCAA] of the degeneration rule at tau on chains idx."""
    fr = {0: [], 1: []}
    for i in idx:
        fr[int(bool(probes[i]["correct"]))].append(codestop_frac_saved(probes[i], tau))
    w, c = np.array(fr[0]), np.array(fr[1])
    if not len(w) or not len(c):
        return np.array([0.0, 0.0])
    return np.array([np.mean(w > 0) - np.mean(c > 0), w.mean() - c.mean()])


def codestop_main(probes, seed=42):
    """Table 2 CoDE-Stop column: tau maximizes AA on the training folds (5-fold StratifiedKFold),
    TCAA reported on the held-out fold. Returns dict with tcaa_mean, tcaa_std (ddof=0), aa_mean (pp)."""
    y = np.array([int(r["correct"]) for r in probes])
    fold_tcaa, fold_aa = [], []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(len(y)), y):
        best_tau, best_aa = CS_TAU_GRID[0], -9.0
        for tau in CS_TAU_GRID:
            aa_tr = codestop_metrics(probes, tr, tau)[0]
            if aa_tr > best_aa:
                best_aa, best_tau = aa_tr, tau
        aa_te, tcaa_te = codestop_metrics(probes, te, best_tau)
        fold_tcaa.append(tcaa_te); fold_aa.append(aa_te)
    return {"tcaa_mean": float(np.mean(fold_tcaa)) * 100, "tcaa_std": float(np.std(fold_tcaa)) * 100,
            "aa_mean": float(np.mean(fold_aa)) * 100, "fold_tcaa": [float(x) * 100 for x in fold_tcaa],
            "n_total": len(probes), "n_eligible": sum(len(r.get("prob_checks", [])) >= MIN_CHECKPOINTS for r in probes)}


def codestop_nested(probes, seeds=(0, 1, 2)):
    """Supplement R CoDE-Stop column. The degeneration score has no fitted parameters, so tau is chosen on the
    training folds directly (AA-optimal and TCAA-optimal); mean over seeds of the mean over 5 folds (pp)."""
    y = np.array([int(bool(r["correct"])) for r in probes])
    per = []
    for seed in seeds:
        fr = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
            tab = np.array([codestop_metrics(probes, tr, t) for t in CS_TAU_GRID])
            t_aa, t_tc = CS_TAU_GRID[int(np.argmax(tab[:, 0]))], CS_TAU_GRID[int(np.argmax(tab[:, 1]))]
            m_aa, m_tc = codestop_metrics(probes, te, t_aa), codestop_metrics(probes, te, t_tc)
            fr.append([m_aa[0], m_aa[1], m_tc[1]])
        fr = np.array(fr) * 100
        per.append([fr[:, 0].mean(), fr[:, 1].mean(), fr[:, 2].mean(), fr[:, 1].std(ddof=0) / np.sqrt(5)])
    per = np.array(per)
    return {"aa": float(per[:, 0].mean()), "tcaa_at_aa": float(per[:, 1].mean()),
            "tcaa": float(per[:, 2].mean()), "tcaa_at_aa_se_folds": float(per[:, 3].mean())}
