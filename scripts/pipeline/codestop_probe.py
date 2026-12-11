"""
CoDE-Stop real-signal probe annotation on cached R1-Distill chains (CoDE-Stop baseline).

Writes <out>/<dataset>_probes.json: one entry per chain with prob_checks (per "Wait"
checkpoint: stop_token_idx, total_prob_max, ended_with_think, degen_score,
eff_conf_thr), degen_aborted, conf_aborted, n_checkpoints, gen_tokens, work and
probe_tokens, plus a <dataset>_probes_aa_summary.json with the AA of the
degeneration arm (default and CV-tuned τ) and of a recalibrated arm.

Implements method_codestop verbatim (arXiv:2604.04930) with the following
adaptations documented in code comments where they deviate from the paper:

Context reconstruction (point 1):
  R1-Distill chat template auto-appends '<think>\\n' to the assistant turn.
  Our stored generation text begins *after* that tag (the model continues from
  there). We therefore reconstruct full context as:
    apply_chat_template(prompt) + tokenize(generation, add_special_tokens=False)
  The template already includes <think>; we must NOT insert it again.

Generation prompt (point 2):
  We use our collection-time prompt exactly:
    question + "\\nPlease reason step by step, and put your final answer within \\boxed{}."
  CoDE-Stop's hardcoded "\\n\\n" variant would mismatch our chains.

ewt policy (point 3):
  ewt=True (ended_with_think gate); with '<think>' stripped from generation,
  the probe rarely emits '</think>' in 20 tokens so the confidence-commit arm
  is near-silent. For AA we evaluate ONLY degeneration-triggered aborts.
  We document this explicitly — we are measuring their abort behaviour, not
  the full stop policy.

Wait coverage (point 4):
  Chains with <3 'Wait' occurrences are reported and excluded from AA
  (CoDE-Stop requires >=3 checkpoints for degeneration to fire).

Hyperparameters (point 5):
  δ=0.55 is kept (real signal, same scale as their calibration).
  τ is swept on 5-fold CV training folds only.

Token accounting (point 6):
  Per-chain 'work' (reasoning tokens + probe overhead) is stored for TCAA.

Paper datasets (--dataset; the model id is taken from the dataset entry):
  R1-Distill-Qwen-7B:  r1distill_math500, r1distill_arc, r1distill_humaneval,
                       r1distill_theoremqa, r1distill_mbpp
  R1-Distill-Llama-8B: r1llama_math500, r1llama_gsm8k
Input paths default to the generation output directories under $D2D_OUT_DIR/generalization,
outputs go to $D2D_OUT_DIR/codestop; override with --in / --out.

Example (requires a GPU):
  CUDA_VISIBLE_DEVICES=0 python -u scripts/pipeline/codestop_probe.py \\
      --dataset r1distill_math500
"""

import argparse
import json
import sys
import math
import itertools
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from copy import deepcopy
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2d.paths import out_dir

def cache_to_device(cache, device):
    """No-op: CPU offloading is not used; the KV cache stays on the GPU."""
    return cache

R1_QWEN  = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
R1_LLAMA = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

# Paths are relative to $D2D_OUT_DIR (default ./outputs)
DATASETS = {
    "r1distill_math500": {
        "model": R1_QWEN,
        "path": "generalization/deepseek_r1_distill_qwen_7b_math500/annotated.json",
        "out":  "codestop/r1distill_math500_probes.json",
    },
    "r1distill_arc": {
        "model": R1_QWEN,
        "path": "generalization/deepseek_r1_distill_qwen_7b_arc_challenge/annotated.json",
        "out":  "codestop/r1distill_arc_probes.json",
    },
    "r1distill_humaneval": {
        "model": R1_QWEN,
        "path": "generalization/deepseek_r1_distill_qwen_7b_humaneval/annotated.json",
        "out":  "codestop/r1distill_humaneval_probes.json",
    },
    "r1distill_theoremqa": {
        "model": R1_QWEN,
        "path": "generalization/deepseek_r1_distill_qwen_7b_theoremqa_vllm/annotated.json",
        "out":  "codestop/r1distill_theoremqa_probes.json",
    },
    "r1distill_mbpp": {
        "model": R1_QWEN,
        "path": "generalization/r1distill_mbpp_vllm/annotated.json",
        "out":  "codestop/r1distill_mbpp_probes.json",
    },
    "r1llama_math500": {
        "model": R1_LLAMA,
        "path": "generalization/r1distill_llama8b_math500_vllm/annotated.json",
        "out":  "codestop/r1llama_math500_probes.json",
    },
    "r1llama_gsm8k": {
        "model": R1_LLAMA,
        "path": "generalization/r1distill_llama8b_gsm8k_vllm/annotated.json",
        "out":  "codestop/r1llama_gsm8k_probes.json",
    },
}

# Default CoDE-Stop hyperparameters (swept in CV below)
DEFAULT_DEGEN_THRESHOLD = 9.5
DEFAULT_RAMP_STEPS      = 1
DEFAULT_RAMP_MIN        = 0.90
DEFAULT_CONF_THRESHOLD  = 0.95
DELTA                   = 0.55   # per-pair indicator threshold (verbatim)
STOP_WORD               = "Wait"
MIN_CHECKPOINTS         = 3      # degeneration needs >= 3 checks


# ── Verbatim implementations from method_codestop.py ──────────────────────────

def compute_ramping_threshold(step_i, ramp_steps, ramp_min, ramp_max):
    alpha = min(1.0, step_i / ramp_steps) if ramp_steps > 0 else 1.0
    return ramp_min + (ramp_max - ramp_min) * alpha


def compute_degeneration_score(t_lst, probs_lst, use_log=True):
    """Verbatim from method_codestop.py, use_log=True as default."""
    T_K = t_lst[-1]
    if use_log:
        probs_lst = [math.log(max(p, 1e-12)) for p in probs_lst]

    def v(p1, p2):
        return 1 if 2 * p2 - p1 < DELTA else 0

    def w(Tk, TK):
        if TK <= Tk:
            return 1.0
        return math.log1p(TK / Tk - 1.0) + 1.0

    return sum(
        v(p1, p2) * w(t2, T_K)
        for ((t1, p1), (t2, p2)) in itertools.pairwise(zip(t_lst, probs_lst))
        if p1 > p2   # p-drop filter (verbatim, undocumented in paper)
    )


def probe_confidence(model, probe_ids, kv_cache, tokenizer, stop_ids):
    """
    Generate up to 20 tokens from probe prompt with KV cache,
    return geometric mean of max-token probs (log-space, method=0).
    Verbatim from calcu_max_probs_w_kv with method=0.
    """
    total_steps = 0
    total_log_prob = 0.0
    last_token = -1
    last_max_val = 1.0
    ended_with_stop = False

    if kv_cache is not None:
        curr_kv = cache_to_device(deepcopy(kv_cache), probe_ids.device)
    else:
        curr_kv = None
    torch.cuda.empty_cache()

    with torch.no_grad():
        while last_token not in stop_ids:
            if last_token == -1:
                out = model(input_ids=probe_ids, past_key_values=curr_kv)
            else:
                out = model(
                    input_ids=torch.tensor([[last_token]], device=probe_ids.device),
                    past_key_values=curr_kv,
                )
            logits = out["logits"][0, -1]
            curr_kv = out["past_key_values"]
            probs = F.softmax(logits, dim=-1)
            max_val, max_idx = torch.max(probs, dim=0)

            if last_token != -1:
                total_log_prob += torch.log(max_val).item()

            last_max_val = max_val.item()
            last_token = max_idx.item()
            total_steps += 1
            if total_steps > 20:
                break

    ended_with_stop = last_token in stop_ids
    del curr_kv, out
    torch.cuda.empty_cache()

    if total_steps > 1:
        log_last = math.log(max(last_max_val, 1e-12))
        conf = math.exp((total_log_prob - log_last) / (total_steps - 1))
    else:
        conf = last_max_val

    return float(conf), ended_with_stop


# ── Main probe pass ───────────────────────────────────────────────────────────

def annotate_dataset(dataset_key, in_path, out_path, model, tokenizer, device):
    records  = json.load(open(in_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Probe prefix (verbatim from their trial_answer_ids)
    probe_str  = "\n**Final Answer**\n\nThe final answer is \\boxed"
    probe_ids  = torch.tensor(
        [tokenizer(probe_str, add_special_tokens=False)["input_ids"]],
        device=device,
    )

    # Stop token ids for the PROBE generation (checks if probe emits </think>)
    probe_stop_ids = set(
        tokenizer("</think>", add_special_tokens=False)["input_ids"]
    )

    # "Wait" checkpoint token ids (for finding positions in generation)
    wait_ids = set(tokenizer(STOP_WORD, add_special_tokens=False)["input_ids"])
    wait_ids.add(tokenizer.eos_token_id)

    n_correct = sum(bool(r.get("correct")) for r in records)
    print(f"\n{dataset_key}: n={len(records)}, n_correct={n_correct}")

    results = []
    for idx, rec in enumerate(records):
        question   = rec.get("question", "")
        generation = rec.get("generation", "")
        correct    = bool(rec.get("correct", False))

        # ── Context reconstruction (adaptation point 1 & 2) ──────────────────
        # Use the stored `prompt` field verbatim — this is the exact user content
        # that was used during generation (avoids any string-escaping drift).
        # Template auto-appends <think>\n (confirmed by inspection).
        user_content = rec.get("prompt", question)
        messages     = [{"role": "user", "content": user_content}]
        prompt_ids   = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )
        # Transformers v5 returns BatchEncoding instead of a plain list
        if hasattr(prompt_ids, "input_ids"):
            prompt_ids = list(prompt_ids["input_ids"])
        elif not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids)
        # Tokenize generation WITHOUT special tokens so <think> is NOT re-added
        gen_ids = tokenizer(generation, add_special_tokens=False)["input_ids"]

        # ── Find "Wait" checkpoint positions ─────────────────────────────────
        stop_token_idxs = [
            i for i, tok in enumerate(gen_ids) if tok in wait_ids
        ]
        n_checkpoints = len(stop_token_idxs)

        if n_checkpoints < MIN_CHECKPOINTS:
            # Cannot fire degeneration (adaptation point 4: report these)
            results.append({
                "chain_idx":     idx,
                "correct":       correct,
                "prob_checks":   [],
                "degen_aborted": False,
                "conf_aborted":  False,
                "n_checkpoints": n_checkpoints,
                "gen_tokens":    len(gen_ids),
                "probe_tokens":  0,
            })
            continue

        # ── Incremental KV fill + probe at each checkpoint ───────────────────
        past_kv     = DynamicCache()
        prev_idx    = 0
        prob_checks = []
        degen_aborted = False
        conf_aborted  = False
        total_probe_tokens = 0

        # Initial fill: prompt + gen up to first checkpoint not yet done
        # We fill incrementally from prev_idx each iteration.

        for cp_i, stop_token_idx in enumerate(stop_token_idxs):
            # Fill KV cache from prev checkpoint to this one
            if prev_idx == 0:
                fill_ids_list = prompt_ids + gen_ids[:stop_token_idx]
            else:
                fill_ids_list = gen_ids[prev_idx:stop_token_idx]
            prev_idx = stop_token_idx

            if fill_ids_list:
                fill_tensor = torch.tensor([fill_ids_list], device=device)
                with torch.no_grad():
                    gpu_cache = cache_to_device(past_kv, device)
                    out = model(input_ids=fill_tensor, past_key_values=gpu_cache)
                    past_kv = cache_to_device(out["past_key_values"], "cpu")
                del out, gpu_cache, fill_tensor
                torch.cuda.empty_cache()

            # Run probe (adaptation point 3: ewt=True; probe rarely hits </think>)
            conf, ewt = probe_confidence(
                model, probe_ids, past_kv, tokenizer, probe_stop_ids
            )
            total_probe_tokens += 20  # approximate probe overhead

            # Degeneration score (verbatim, needs >= MIN_CHECKPOINTS)
            prob_checks.append({
                "stop_token_idx": stop_token_idx,
                "total_prob_max": conf,
                "ended_with_think": ewt,
            })
            if len(prob_checks) < MIN_CHECKPOINTS:
                degen_score = 0.0
            else:
                degen_score = compute_degeneration_score(
                    t_lst    =[d["stop_token_idx"] for d in prob_checks],
                    probs_lst=[d["total_prob_max"]  for d in prob_checks],
                    use_log  =True,
                )
            prob_checks[-1]["degen_score"] = float(degen_score)

            # Ramping confidence threshold (swept in CV below)
            eff_conf = compute_ramping_threshold(
                cp_i, DEFAULT_RAMP_STEPS, DEFAULT_RAMP_MIN, DEFAULT_CONF_THRESHOLD
            )
            prob_checks[-1]["eff_conf_thr"] = float(eff_conf)

            # Check stop conditions
            if degen_score > DEFAULT_DEGEN_THRESHOLD:
                degen_aborted = True
                break
            if (ewt) and conf > eff_conf:   # ewt=True gate
                conf_aborted = True
                break

        del past_kv
        torch.cuda.empty_cache()

        # Token accounting (adaptation point 6): reasoning tokens + probe overhead
        work = stop_token_idxs[cp_i] if (degen_aborted or conf_aborted) else len(gen_ids)
        work += total_probe_tokens

        results.append({
            "chain_idx":     idx,
            "correct":       correct,
            "prob_checks":   prob_checks,
            "degen_aborted": degen_aborted,
            "conf_aborted":  conf_aborted,
            "n_checkpoints": n_checkpoints,
            "gen_tokens":    len(gen_ids),
            "work":          work,
            "probe_tokens":  total_probe_tokens,
        })

        if idx % 50 == 0:
            n_d = sum(r["degen_aborted"] for r in results)
            print(f"  [{idx}/{len(records)}] degen_aborted so far: {n_d}")

    json.dump(results, open(out_path, "w"), indent=2)
    print(f"Saved {len(results)} chains → {out_path}")
    return results


# ── AA evaluation (default hyperparams) ──────────────────────────────────────

def compute_aa_degen(results):
    """AA counting only degen-triggered aborts (the abort arm of CoDE-Stop)."""
    correct_ids = [r["chain_idx"] for r in results if r["correct"]]
    wrong_ids   = [r["chain_idx"] for r in results if not r["correct"]]
    aborted     = {r["chain_idx"] for r in results if r["degen_aborted"]}
    tpr = sum(c in aborted for c in wrong_ids)   / max(len(wrong_ids), 1)
    fpr = sum(c in aborted for c in correct_ids) / max(len(correct_ids), 1)
    return tpr - fpr, tpr, fpr


# ── CV-tuned AA (sweep τ on training folds) ───────────────────────────────────

def compute_aa_cv_tuned(results):
    """
    5-fold CV: sweep τ ∈ [0.5, 30] on training fold to pick best degen threshold,
    then evaluate it on the held-out fold.
    """
    from sklearn.model_selection import StratifiedKFold

    chain_labels = np.array([int(r["correct"]) for r in results])
    n_chains     = len(results)
    ci_to_result = {r["chain_idx"]: r for r in results}

    kf      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aa = []
    tau_grid = np.linspace(0.5, 30, 60)

    for tr_idx, te_idx in kf.split(np.arange(n_chains), chain_labels):
        # Pick best τ on training fold
        best_tr_aa, best_tau = -1.0, DEFAULT_DEGEN_THRESHOLD
        for tau in tau_grid:
            aa_tr = _aa_with_tau(results, tr_idx, tau)
            if aa_tr > best_tr_aa:
                best_tr_aa, best_tau = aa_tr, tau

        # Evaluate best τ on test fold
        aa_te = _aa_with_tau(results, te_idx, best_tau)
        fold_aa.append(aa_te)

    return float(np.mean(fold_aa)), float(np.std(fold_aa))


def _aa_with_tau(results, chain_idxs, tau):
    subset       = [results[i] for i in chain_idxs]
    correct_ids  = [r["chain_idx"] for r in subset if r["correct"]]
    wrong_ids    = [r["chain_idx"] for r in subset if not r["correct"]]

    def aborted(rec, tau):
        pcs = rec["prob_checks"]
        if len(pcs) < MIN_CHECKPOINTS:
            return False
        for i, pc in enumerate(pcs):
            if i + 1 < MIN_CHECKPOINTS:
                continue
            if pc.get("degen_score", 0.0) > tau:
                return True
        return False

    tpr = sum(aborted(results[c], tau) for c in wrong_ids)   / max(len(wrong_ids), 1)
    fpr = sum(aborted(results[c], tau) for c in correct_ids) / max(len(correct_ids), 1)
    return tpr - fpr


# ── Recal arm: probe confidence + position → LogReg ──────────────────────────

def compute_aa_recal(results):
    """5-fold CV LogReg on [conf, step_frac, log_step_frac]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    rows, labels, chain_ids = [], [], []
    chain_labels = np.array([int(r["correct"]) for r in results])

    for r in results:
        cid = r["chain_idx"]
        pcs = r["prob_checks"]
        T   = r["n_checkpoints"]
        if not pcs:
            continue
        y = int(r["correct"])
        for i, pc in enumerate(pcs):
            conf = pc.get("total_prob_max", 0.0)
            frac = (i + 1) / max(T, 1)
            rows.append([conf, frac, float(i)])
            labels.append(y)
            chain_ids.append(cid)

    if len(rows) < 10:
        return None, None, None

    X   = np.nan_to_num(np.array(rows,     dtype=np.float32))
    y   = np.array(labels,   dtype=np.int32)
    cid = np.array(chain_ids, dtype=np.int32)

    n_chains = len(results)
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_by_chain = {}

    for tr_idx, te_idx in kf.split(np.arange(n_chains), chain_labels):
        mask_tr = np.isin(cid, tr_idx)
        mask_te = np.isin(cid, te_idx)
        Xtr, Xte = X[mask_tr], X[mask_te]
        ytr = chain_labels[cid[mask_tr]]
        cids_te = cid[mask_te]

        sc  = StandardScaler()
        clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                                  class_weight="balanced")
        clf.fit(sc.fit_transform(Xtr), ytr)
        pte = clf.predict_proba(sc.transform(Xte))[:, 1]

        for ci, p in zip(cids_te, pte):
            probs_by_chain.setdefault(int(ci), []).append(float(p))

    correct_ids = [r["chain_idx"] for r in results if r["correct"]]
    wrong_ids   = [r["chain_idx"] for r in results if not r["correct"]]

    def aborted_recal(cid, thr):
        return any((1 - p) >= thr for p in probs_by_chain.get(cid, []))

    best_aa, best_thr = -1.0, 0.5
    for thr in np.linspace(0, 1, 201):
        tpr = sum(aborted_recal(c, thr) for c in wrong_ids)   / max(len(wrong_ids), 1)
        fpr = sum(aborted_recal(c, thr) for c in correct_ids) / max(len(correct_ids), 1)
        if tpr - fpr > best_aa:
            best_aa, best_thr = tpr - fpr, thr

    tpr = sum(aborted_recal(c, best_thr) for c in wrong_ids)   / max(len(wrong_ids), 1)
    fpr = sum(aborted_recal(c, best_thr) for c in correct_ids) / max(len(correct_ids), 1)
    return float(best_aa), float(tpr), float(fpr)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="r1distill_math500",
                        choices=list(DATASETS.keys()))
    parser.add_argument("--in", dest="inp", default=None,
                        help="annotated.json to probe (default: from --dataset, under $D2D_OUT_DIR)")
    parser.add_argument("--out", default=None,
                        help="probes JSON to write (default: from --dataset, under $D2D_OUT_DIR)")
    parser.add_argument("--model", default=None,
                        help="HF model id (default: the model of --dataset)")
    parser.add_argument("--skip-probe", action="store_true",
                        help="Skip model load if probes JSON already exists")
    parser.add_argument("--d2d_results", default=None,
                        help="Optional JSON {dataset: {'vanilla': {'aa': ...}}} with D2D-LogReg AA, "
                             "only used for the printed comparison")
    args = parser.parse_args()

    cfg      = DATASETS[args.dataset]
    MODEL_ID = args.model or cfg["model"]
    in_path  = Path(args.inp)  if args.inp  else out_dir() / cfg["path"]
    out_path = Path(args.out)  if args.out  else out_dir() / cfg["out"]

    if args.skip_probe and out_path.exists():
        print(f"Loading cached probes from {out_path}")
        results = json.load(open(out_path))
    else:
        print(f"Loading {MODEL_ID} ...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, device_map="cuda",
            trust_remote_code=True,
        )
        model.eval()
        print(f"Model loaded on {next(model.parameters()).device}")
        results = annotate_dataset(args.dataset, in_path, out_path, model, tokenizer,
                                   next(model.parameters()).device)

    # ── Stats ──────────────────────────────────────────────────────────────
    n_total   = len(results)
    n_skipped = sum(1 for r in results if r["n_checkpoints"] < MIN_CHECKPOINTS)
    n_degen   = sum(r["degen_aborted"] for r in results)
    n_conf    = sum(r["conf_aborted"]  for r in results)

    print(f"\nCoverage report ({args.dataset}):")
    print(f"  Total chains:            {n_total}")
    print(f"  Skipped (<{MIN_CHECKPOINTS} Wait):       {n_skipped} ({n_skipped/n_total*100:.1f}%)")
    print(f"  Degen-aborted:           {n_degen}")
    print(f"  Confidence-committed:    {n_conf}")

    # ── AA evaluation ──────────────────────────────────────────────────────
    aa_def, tpr_d, fpr_d = compute_aa_degen(results)
    aa_cv,  std_cv       = compute_aa_cv_tuned(results)
    aa_recal, tpr_r, fpr_r = compute_aa_recal(results)

    # D2D from saved results (optional)
    d2d_aa = None
    gen_path = Path(args.d2d_results) if args.d2d_results else None
    if gen_path is not None and gen_path.exists():
        key_map = {
            "r1distill_math500":  "r1distill_math500",
            "r1distill_arc":      "r1distill_arc",
            "r1distill_humaneval":"r1distill_humaneval",
            "r1llama_math500":    "r1llama_math500",
            "r1llama_gsm8k":      "r1llama_gsm8k",
        }
        k = key_map.get(args.dataset)
        gen_data = json.load(open(gen_path))
        if k and k in gen_data:
            d2d_aa = gen_data[k]["vanilla"]["aa"]

    print(f"\n{'='*65}")
    print(f"CoDE-Stop comparison: {args.dataset}")
    print(f"{'='*65}")
    print(f"{'Method':<45} {'AA':>8}")
    print("-" * 55)
    print(f"{'CoDE-Stop degen (default τ=9.5)':<45} {aa_def*100:>+7.1f}%  TPR={tpr_d*100:.1f}% FPR={fpr_d*100:.1f}%")
    print(f"{'CoDE-Stop degen (CV-tuned τ)':<45} {aa_cv*100:>+7.1f}% ±{std_cv*100:.1f}%")
    if aa_recal is not None:
        print(f"{'CoDE-Stop-recal (conf + position, LogReg)':<45} {aa_recal*100:>+7.1f}%  TPR={tpr_r*100:.1f}% FPR={fpr_r*100:.1f}%")
    if d2d_aa is not None:
        print(f"{'D2D-LogReg (saved)':<45} {d2d_aa*100:>+7.1f}%")
    if aa_recal:
        print(f"\nCalibration lift (CoDE-Stop raw → recal): {(aa_recal - aa_cv)*100:>+.1f}pp")
    if d2d_aa and aa_recal:
        print(f"D2D lead over CoDE-Stop-recal: {(d2d_aa - aa_recal)*100:>+.1f}pp")

    summary = {
        "dataset":       args.dataset,
        "n_total":       n_total,
        "n_skipped_lt3": n_skipped,
        "n_degen_aborted": n_degen,
        "codestop_degen_default":  {"aa": aa_def, "tpr": tpr_d, "fpr": fpr_d},
        "codestop_degen_cv_tuned": {"aa": aa_cv,  "std": std_cv},
        "codestop_recal":          {"aa": aa_recal, "tpr": tpr_r, "fpr": fpr_r},
        "d2d_logreg_aa": d2d_aa,
    }
    sout = out_path.with_name(out_path.stem + "_aa_summary.json")
    json.dump(summary, open(sout, "w"), indent=2)
    print(f"\nSummary → {sout}")


if __name__ == "__main__":
    main()
