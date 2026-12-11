"""Annotate reasoning chains: answer extraction and scoring, entropy-collapse onset, flow-defect onset.

MATH-Hard scoring uses ``math_verify`` when it is installed and silently falls back to a
normalised string match otherwise; install ``math-verify`` to reproduce the released labels.
HumanEval and MBPP answers are scored by executing the extracted code with ``python3``.
"""

import re
import json
import numpy as np
from pathlib import Path


def detect_collapse(step_entropies, theta_L=1.0, theta_H=3.5,
                    eps1=0.05, delta=0.1, k_osc=3, window=5):
    """
    Returns per-step collapse flags: dict with keys fix, diff, osc, any.
    Each value is a list of booleans, one per step.
    """
    H = np.array(step_entropies, dtype=float)
    S = len(H)

    fix = [False] * S
    diff = [False] * S
    osc = [False] * S

    for s in range(S):
        win_start = max(0, s - window + 1)
        win = H[win_start: s + 1]
        sigma2 = float(np.var(win))
        mu_win = float(np.mean(win))
        Hs = H[s]
        dHs = H[s] - H[s - 1] if s >= 1 else 0.0

        # Type I: Entropic Fixation
        # Require a full window to avoid trivial step-0 false positive
        # (single-element window always has sigma2=0, so it would fire on every chain).
        if s >= window - 1 and sigma2 < eps1 and Hs < theta_L:
            fix[s] = True

        # Type II: Entropic Diffusion
        if mu_win > theta_H and dHs > 0:
            diff[s] = True

        # Type III: Entropic Oscillation
        if s >= window:
            sign_changes = 0
            abs_vels = []
            for j in range(s - window + 1, s + 1):
                if j >= 1:
                    v_j = H[j] - H[j - 1]
                    v_prev = H[j - 1] - H[j - 2] if j >= 2 else 0.0
                    abs_vels.append(abs(v_j))
                    if v_j * v_prev < 0:
                        sign_changes += 1
            mean_abs = float(np.mean(abs_vels)) if abs_vels else 0.0
            if sign_changes >= k_osc and mean_abs > delta:
                osc[s] = True

    any_collapse = [f or d or o for f, d, o in zip(fix, diff, osc)]

    return {"fix": fix, "diff": diff, "osc": osc, "any": any_collapse}


def first_collapse_step(collapse_flags):
    """Return the index of the first step where any collapse occurs, or None."""
    for i, flag in enumerate(collapse_flags["any"]):
        if flag:
            return i
    return None


def detect_flow_defects(steps, v_min=None, c_min=None, e_max=None):
    """
    Flag steps with flow defects using percentile-calibrated thresholds.
    If thresholds not provided, calibrates them from the data (15th/85th pct).
    Returns per-step flags dict and the calibrated thresholds.
    """
    v_vals = [s["v_s"] for s in steps if s.get("v_s") is not None]
    c_vals = [s["c_s"] for s in steps if s.get("c_s") is not None]
    e_vals = [s["e_s"] for s in steps if s.get("e_s") is not None]

    if v_min is None:
        v_min = float(np.percentile(v_vals, 15)) if v_vals else 0.0
    if c_min is None:
        c_min = float(np.percentile(c_vals, 15)) if c_vals else -1.0
    if e_max is None:
        e_max = float(np.percentile(e_vals, 85)) if e_vals else float("inf")

    stagnation, shear, shock, any_defect = [], [], [], []
    for s in steps:
        v_s = s.get("v_s")
        c_s = s.get("c_s")
        e_s = s.get("e_s")

        is_stagnation = (v_s is not None and v_s < v_min)
        is_shear      = (c_s is not None and c_s < c_min)
        is_shock      = (e_s is not None and e_s > e_max)

        stagnation.append(is_stagnation)
        shear.append(is_shear)
        shock.append(is_shock)
        any_defect.append(is_stagnation or is_shear or is_shock)

    return (
        {"stagnation": stagnation, "shear": shear, "shock": shock, "any": any_defect},
        {"v_min": v_min, "c_min": c_min, "e_max": e_max},
    )


def first_flow_defect_step(defect_flags):
    """Return the index of the first step with any flow defect, or None."""
    for i, flag in enumerate(defect_flags["any"]):
        if flag:
            return i
    return None


def _extract_last_boxed(text):
    """Extract content of the LAST \\boxed{} with proper nested-brace matching."""
    results = []
    i = 0
    while i < len(text):
        idx = text.find(r'\boxed{', i)
        if idx == -1:
            break
        start = idx + len(r'\boxed{')
        depth, j = 1, start
        while j < len(text) and depth > 0:
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[start:j - 1])
        i = idx + 1
    return results[-1].strip() if results else None


def _extract_code(generation):
    """Extract Python code from a model generation (handles markdown code blocks)."""
    # Prefer ```python ... ``` blocks
    m = re.search(r'```python\s*\n(.*?)```', generation, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fall back to generic ``` ... ``` blocks
    m = re.search(r'```\s*\n(.*?)```', generation, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fall back to first def block in the text
    m = re.search(r'(def\s+\w+\s*\(.*)', generation, re.DOTALL)
    if m:
        return m.group(1).strip()
    return generation.strip()


def _exec_humaneval(code, gold_json, timeout=10):
    """Execute HumanEval code against its test harness; return True if all tests pass."""
    import subprocess, json as _json
    try:
        data = _json.loads(gold_json)
    except Exception:
        return False
    test_code    = data.get("test", "")
    entry_point  = data.get("entry_point", "")
    full_code    = code + "\n\n" + test_code + f"\ncheck({entry_point})"
    try:
        proc = subprocess.run(
            ["python3", "-c", full_code],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def extract_final_answer(generation, benchmark):
    """Extract the final answer from a model generation."""
    if benchmark in ("humaneval", "mbpp"):
        return _extract_code(generation)

    if benchmark in ("math500",):
        ans = _extract_last_boxed(generation)
        if ans is not None:
            return ans
        # Decode byte-level BPE (Ġ=space, Ċ=newline) for pattern matching
        gen_dec = generation.replace("Ġ", " ").replace("Ċ", "\n")
        tail = gen_dec[-600:]
        # 1. "The [final] answer is: ..." – capture everything after the colon
        #    until end-of-line or sentence end, handles fractions, expressions, tuples
        m = re.search(
            r"[Tt]he\s+(?:final\s+)?answer\s+is[:\s]+\$?(.+?)(?:\$\s*(?:\.|$)|\.$|$)",
            tail,
            re.MULTILINE,
        )
        if m:
            ans = m.group(1).strip().rstrip(".$,;")
            if ans:
                return ans
        # 2. Last \boxed{}-like expression in the tail
        ans = _extract_last_boxed(tail)
        if ans is not None:
            return ans
        # 3. Last \$...\$ math expression in the tail (handles fractions, tuples)
        math_exprs = re.findall(r"\$([^$\n]{1,80})\$", tail)
        if math_exprs:
            return math_exprs[-1].strip()
        # 4. Last number in the TAIL only (not entire generation) to avoid
        #    picking up intermediate computation steps
        nums = re.findall(r"-?\d+\.?\d*", tail[-200:])
        return nums[-1] if nums else ""

    if benchmark == "gsm8k":
        m = re.search(r"####\s*(.+)", generation)
        if m:
            return m.group(1).strip()
        nums = re.findall(r"-?\d+\.?\d*", generation)
        return nums[-1] if nums else ""

    if benchmark in ("arc_challenge", "gpqa_diamond"):
        tail = generation[-300:]
        # prefer "The answer is (X)" pattern
        m = re.search(r"[Tt]he answer is\s*\(?([A-D])\)?", tail)
        if m:
            return m.group(1).upper()
        # fallback: last standalone letter
        m = re.search(r"\b([A-D])\b(?=[^A-Za-z]*$)", tail)
        return m.group(1).upper() if m else ""

    if benchmark == "folio":
        gen_lower = generation.lower()
        if "true" in gen_lower[-300:]:
            return "true"
        if "false" in gen_lower[-300:]:
            return "false"
        return "unknown"

    if benchmark == "theoremqa":
        # DeepSeek-R1-Distill and similar reasoning models put the answer in \boxed{}
        ans = _extract_last_boxed(generation)
        if ans is not None:
            return ans
        # Bool fallback: look in the last 400 chars
        tail = generation.lower()[-400:]
        if "true" in tail and "false" not in tail:
            return "true"
        if "false" in tail and "true" not in tail:
            return "false"
        # Numeric fallback: last number in the generation
        nums = re.findall(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?", generation)
        return nums[-1] if nums else ""

    return generation.strip()[-200:]


def _normalise(text):
    """Strip whitespace and trailing punctuation for loose comparison."""
    return text.strip().rstrip(".,;:").strip().lower()


def _exec_mbpp(code, gold_json, timeout=10):
    """Execute MBPP code against its test_list assertions; return True if all pass."""
    import subprocess, json as _json, re as _re
    try:
        data = _json.loads(gold_json)
    except Exception:
        return False
    test_list = data.get("test_list", [])
    if not test_list:
        return False

    # Extract expected function name from first test assertion (e.g. "assert cube_nums(...")
    expected_fn = None
    m = _re.search(r'assert\s+(\w+)\s*\(', test_list[0])
    if m:
        expected_fn = m.group(1)

    # Find what function(s) the model defined
    defined_fns = _re.findall(r'^def\s+(\w+)\s*\(', code, _re.MULTILINE)

    # If expected name is missing but exactly one function was defined, alias it
    alias = ""
    if expected_fn and defined_fns and expected_fn not in defined_fns:
        alias = f"\n{expected_fn} = {defined_fns[-1]}\n"

    tests = "\n".join(test_list)
    full_code = code + alias + "\n\n" + tests
    try:
        proc = subprocess.run(
            ["python3", "-c", full_code],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def score_answer(predicted, gold, benchmark):
    """Score predicted vs gold using math_verify for MATH (handles equivalences)."""
    if benchmark == "humaneval":
        return _exec_humaneval(predicted, gold)
    if benchmark == "mbpp":
        return _exec_mbpp(predicted, gold)

    if benchmark == "math500":
        try:
            from math_verify import parse, verify
            g = parse(r"\boxed{" + gold + "}")
            p = parse(r"\boxed{" + predicted + "}")
            return bool(verify(g, p))
        except Exception:
            pass
        # Fallback: string normalisation
        def _norm(t):
            t = re.sub(r'\\[dt]frac', r'\\frac', t.strip())
            t = re.sub(r'\s*([+\-*/=,])\s*', r'\1', t)
            return t.strip().rstrip(".,;:").lower()
        return _norm(predicted) == _norm(gold)
    if benchmark == "theoremqa":
        pred_clean = re.sub(r"[^0-9eE.\-+truefalse]", " ", predicted.lower()).split()
        # Try numeric comparison first (relative tolerance 1e-3, matching TheoremQA eval)
        try:
            p_val = float(pred_clean[-1]) if pred_clean else None
            g_val = float(gold)
            if p_val is not None:
                denom = abs(g_val) if abs(g_val) > 1e-9 else 1.0
                return abs(p_val - g_val) / denom < 1e-3
        except (ValueError, IndexError):
            pass
        # Bool comparison
        pred_bool = "true" if any(w in predicted.lower() for w in ("true", "yes")) else "false"
        return pred_bool == gold.lower()
    return _normalise(predicted) == _normalise(gold)


def annotate(results, cfg):
    annotated = []
    for rec in results:
        step_entropies = rec["step_entropies"]
        collapse_flags = detect_collapse(
            step_entropies,
            theta_L=cfg.get("theta_L", 1.0),
            theta_H=cfg.get("theta_H", 3.5),
            eps1=cfg.get("eps1", 0.05),
            delta=cfg.get("delta", 0.1),
            k_osc=cfg.get("k_osc", 3),
            window=cfg.get("window_size", 5),
        )

        predicted = extract_final_answer(rec["generation"], rec["benchmark"])
        correct = score_answer(predicted, rec["gold"], rec["benchmark"])

        onset = first_collapse_step(collapse_flags)

        # Flow defect onset (only if flow features present)
        flow_defect_flags = None
        flow_defect_onset = None
        steps = rec.get("steps", [])
        if steps and steps[0].get("v_s") is not None:
            flow_defect_flags, _ = detect_flow_defects(steps)
            flow_defect_onset = first_flow_defect_step(flow_defect_flags)

        annotated.append({
            **rec,
            "predicted": predicted,
            "correct": correct,
            "collapse": collapse_flags,
            "collapse_onset": onset,
            "collapse_type": (
                "fix" if collapse_flags["fix"][onset] else
                "diff" if collapse_flags["diff"][onset] else
                "osc" if collapse_flags["osc"][onset] else "none"
            ) if onset is not None else "none",
            "flow_defect_onset": flow_defect_onset,
        })

    return annotated


def save_annotated(annotated, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(annotated, f, indent=2)


def print_summary(annotated):
    total = len(annotated)
    correct = sum(r["correct"] for r in annotated)
    collapsed = sum(1 for r in annotated if r["collapse_onset"] is not None)
    n_fix = sum(1 for r in annotated if r["collapse_type"] == "fix")
    n_diff = sum(1 for r in annotated if r["collapse_type"] == "diff")
    n_osc = sum(1 for r in annotated if r["collapse_type"] == "osc")

    print(f"Total: {total} | Correct: {correct} ({100*correct/total:.1f}%)")
    print(f"Collapsed: {collapsed} ({100*collapsed/total:.1f}%)")
    print(f"  Fixation: {n_fix} | Diffusion: {n_diff} | Oscillation: {n_osc}")
