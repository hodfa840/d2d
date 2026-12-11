"""ActionabilityBench: construction and evaluation.

Construction. MATH-500 traces of five models are pooled. Each trace is assigned to one of four quadrants by
correctness x chain length, with class-specific medians of the step count as the length cut:

    correct_short  correct, n_steps <  median over correct traces
    correct_long   correct, n_steps >= median over correct traces
    wrong_short    wrong,   n_steps <  median over wrong traces
    wrong_long     wrong,   n_steps >= median over wrong traces

A trace is flagged ``possibly_truncated`` when its generation has more than 3.5 x max_new_tokens characters;
flagged traces are excluded from the evaluation.

Evaluation. Four pairwise conditions combine the correct chains of one quadrant with the wrong chains of
another; Confound-Flip pairs long correct chains with short wrong ones, reversing the usual length
advantage. Every method is evaluated inside each condition: Any-step, Window=3 and Entropy-85 are in-sample
rules; D2D-LogReg (11-column step matrix, d2d.features.probe_matrix11) and D2D-Causal use 5-fold
StratifiedKFold (seed 42) with tau tuned on the scored fold over arange(0.3, 0.95, 0.05).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .baselines import any_step, window_rule, entropy_pct_rule
from .features import probe_matrix11
from .protocol_main import run_probe_cv

QUADRANTS = ["correct_short", "correct_long", "wrong_short", "wrong_long"]
TRUNC_CHAR_RATIO = 3.5

# Sources of the released benchmark: pipeline output directory (under <out-dir>/generalization) per model.
SOURCES = [
    {"model_key": "DS-Math-7B-RL", "model_id": "deepseek-ai/deepseek-math-7b-rl",
     "dir": "deepseek_math_7b_rl_math500_run2", "max_new_tokens": 3900},
    {"model_key": "Qwen3-8B", "model_id": "Qwen/Qwen3-8B", "dir": "qwen3_8b_math500", "max_new_tokens": 4096},
    {"model_key": "Qwen2.5-7B", "model_id": "Qwen/Qwen2.5-7B-Instruct", "dir": "qwen2.5_7b_instruct_math500",
     "max_new_tokens": 4096},
    {"model_key": "Qwen3-30B", "model_id": "Qwen/Qwen3-30B-A3B", "dir": "qwen3_30b_a3b_math500",
     "max_new_tokens": 8192},
    {"model_key": "R1-Distill", "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
     "dir": "deepseek_r1_distill_qwen_7b_math500", "max_new_tokens": 8192},
]

PAIRS = [
    {"name": "easy", "correct_q": "correct_short", "wrong_q": "wrong_long", "note": "length favours detection"},
    {"name": "ctrl_short", "correct_q": "correct_short", "wrong_q": "wrong_short", "note": "both classes short"},
    {"name": "ctrl_long", "correct_q": "correct_long", "wrong_q": "wrong_long", "note": "both classes long"},
    {"name": "confound_flip", "correct_q": "correct_long", "wrong_q": "wrong_short",
     "note": "correct chains longer than wrong ones"},
]
METHODS = ["Any-step", "Window=3", "Entropy-85", "D2D-LogReg", "D2D-Causal"]


# ── construction ─────────────────────────────────────────────────────────────
def load_source(path, src):
    data = json.load(open(path))
    trunc_th = TRUNC_CHAR_RATIO * src["max_new_tokens"]
    out = []
    for r in data:
        n_chars = len(r.get("generation", ""))
        out.append({"problem_id": r["id"], "model_key": src["model_key"], "model_id": src["model_id"],
                    "benchmark": r.get("benchmark", "math500"), "question": r["question"], "gold": r["gold"],
                    "generation": r.get("generation", ""), "predicted": r.get("predicted", ""),
                    "correct": bool(r.get("correct", False)), "n_steps": len(r.get("steps", [])),
                    "n_chars": n_chars, "steps": r.get("steps", []), "step_entropies": r.get("step_entropies", []),
                    "features": r.get("features", []), "collapse_onset": r.get("collapse_onset"),
                    "flow_defect_onset": r.get("flow_defect_onset"), "possibly_truncated": n_chars > trunc_th})
    return out


def assign_quadrants(records):
    """Add 'quadrant' in place; returns the two class medians (correct, wrong)."""
    med_c = float(np.median([r["n_steps"] for r in records if r["correct"]]))
    med_w = float(np.median([r["n_steps"] for r in records if not r["correct"]]))
    for r in records:
        if r["correct"]:
            r["quadrant"] = "correct_short" if r["n_steps"] < med_c else "correct_long"
        else:
            r["quadrant"] = "wrong_short" if r["n_steps"] < med_w else "wrong_long"
    return med_c, med_w


def statistics(records, med_c, med_w):
    st = {"version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(),
          "total_traces": len(records), "n_problems": len({r["problem_id"] for r in records}),
          "n_models": len({r["model_key"] for r in records}), "n_correct": sum(r["correct"] for r in records),
          "possibly_truncated": sum(r["possibly_truncated"] for r in records),
          "length_thresholds": {"correct_median_steps": med_c, "wrong_median_steps": med_w},
          "by_quadrant": {}, "by_model": {}}
    for q in QUADRANTS:
        qr = [r for r in records if r["quadrant"] == q]
        steps = [r["n_steps"] for r in qr]
        st["by_quadrant"][q] = {"n": len(qr), "mean_steps": float(np.mean(steps)) if steps else 0.0,
                                "median_steps": float(np.median(steps)) if steps else 0.0,
                                "possibly_truncated": sum(r["possibly_truncated"] for r in qr)}
    for m in sorted({r["model_key"] for r in records}):
        mr = [r for r in records if r["model_key"] == m]
        st["by_model"][m] = {"n": len(mr), "accuracy": sum(r["correct"] for r in mr) / len(mr),
                             "by_quadrant": {q: sum(r["quadrant"] == q for r in mr) for q in QUADRANTS}}
    return st


def build(gen_dir, out, sources=SOURCES):
    """Build the benchmark from pipeline outputs ``<gen_dir>/<source dir>/annotated.json``."""
    records = []
    for src in sources:
        p = Path(gen_dir) / src["dir"] / "annotated.json"
        if not p.exists():
            print(f"  skip {src['model_key']}: {p} not found")
            continue
        records += load_source(p, src)
    med_c, med_w = assign_quadrants(records)
    st = statistics(records, med_c, med_w)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    json.dump(records, open(out / "actionability_bench.json", "w"))
    json.dump(st, open(out / "statistics.json", "w"), indent=2)
    return records, st


# ── evaluation ───────────────────────────────────────────────────────────────
def _summ(folds, n):
    f = np.array(folds)
    return {"adv": float(f[:, 0].mean()), "adv_std": float(f[:, 0].std()), "tpr": float(f[:, 1].mean()),
            "fpr": float(f[:, 2].mean()), "n": n}


def logreg_on_subset(records, seed=42):
    if len(records) < 10:
        return {"adv": 0.0, "tpr": 0.0, "fpr": 0.0, "n": len(records)}
    n_chains = len({c for c in probe_matrix11(records)[2]})
    return _summ(run_probe_cv(records, seed=seed, n_splits=min(5, n_chains // 2)), len(records))


def causal_on_subset(records, seed=42, epochs=60, lr=1e-3):
    from .causal import run_causal_cv_standardized
    folds = run_causal_cv_standardized(records, grouped=False, seed=seed, epochs=epochs, lr=lr)
    return _summ(folds, len(records)) if folds else {"adv": 0.0, "tpr": 0.0, "fpr": 0.0, "n": len(records)}


def baselines_on_subset(records):
    a = any_step(records); w = window_rule(records, v_pct=25, win=3); e = entropy_pct_rule(records, h_pct=85)
    return {"Any-step": {"adv": a[0], "tpr": a[1], "fpr": a[2]},
            "Window=3": {"adv": w[0], "tpr": w[1], "fpr": w[2]},
            "Entropy-85": {"adv": e[0], "tpr": e[1], "fpr": e[2]}}


def eval_pair(correct, wrong, causal=True, seed=42):
    combined = correct + wrong
    out = baselines_on_subset(combined)
    out["D2D-LogReg"] = logreg_on_subset(combined, seed)
    if causal:
        out["D2D-Causal"] = causal_on_subset(combined, seed)
    return out


def evaluate(records, causal=True, seed=42):
    clean = [r for r in records if not r.get("possibly_truncated", False)]
    by_q = {q: [r for r in clean if r.get("quadrant") == q] for q in QUADRANTS}
    rep = {"by_pair": {}, "n_clean": len(clean), "n_truncated": len(records) - len(clean),
           "quadrant_counts": {q: len(v) for q, v in by_q.items()}}
    for cfg in PAIRS:
        rep["by_pair"][cfg["name"]] = eval_pair(by_q[cfg["correct_q"]], by_q[cfg["wrong_q"]], causal, seed)
    rep["overall"] = eval_pair(by_q["correct_short"] + by_q["correct_long"],
                               by_q["wrong_short"] + by_q["wrong_long"], causal, seed)
    return rep
