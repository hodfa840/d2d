"""
Generate and annotate reasoning chains with a vLLM server (no hidden states).

Per-token entropy is approximated from vLLM's top-k logprobs (renormalised top-20), so
no HF forward pass is needed; several requests run concurrently. Steps are segmented at
. ! ? or newline and each chain is scored and annotated (answer, correctness,
entropy-collapse onset). v_s, c_s, e_s are left empty here; add them afterwards with
scripts/pipeline/add_flow_features.py (one teacher-forced HF pass).

Prompts come from load_benchmark(bench) without a model name: the user template of the
default model config (DS-Math-7B-RL boxed-answer instruction) or of the benchmark (ARC-C,
GPQA, TheoremQA), with no system prompt. The request carries only that user turn (no
chat_template_kwargs), so Qwen3 runs in its default thinking mode here.

Paper settings produced with this script (all --temperature 0 --top_logprobs 20
--workers 4 --seed 42), then add_flow_features.py:
  Qwen3-8B             GSM8K         --model Qwen/Qwen3-8B --bench gsm8k --n 1000 --max_tok 4096
  Qwen3-8B             ARC-C         --model Qwen/Qwen3-8B --bench arc_challenge --n 1172 --max_tok 4096
  Qwen3-8B             GPQA-Diamond  --model Qwen/Qwen3-8B --bench gpqa_diamond --n 198 --max_tok 4096
  R1-Distill-Llama-8B  MATH-Hard     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --bench math500
                                     --n 1000 --max_tok 4096
                                     --out $D2D_OUT_DIR/generalization/r1distill_llama8b_math500_vllm
  R1-Distill-Llama-8B  GSM8K         same with --bench gsm8k
                                     --out $D2D_OUT_DIR/generalization/r1distill_llama8b_gsm8k_vllm
  R1-Distill-Qwen-7B   MBPP          --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --bench mbpp
                                     --n 257 --max_tok 4096
                                     --out $D2D_OUT_DIR/generalization/r1distill_mbpp_vllm
  R1-Distill-Qwen-7B   TheoremQA     --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --bench theoremqa
                                     --n 500 --max_tok 16000, then teacher_force_entropy.py
                                     (generated with an earlier two-pass version of this script)

Start the vLLM server separately:
    python -m vllm.entrypoints.openai.api_server \\
        --model <MODEL_ID> \\
        --max-model-len 32768 \\
        --dtype bfloat16 \\
        --port 8001 \\
        --gpu-memory-utilization 0.45

Then run (requires a GPU for the server):
    python -u scripts/pipeline/generate_vllm.py \\
        --model  Qwen/Qwen3-8B \\
        --bench  gsm8k \\
        --n      1000 \\
        --max_tok 4096 \\
        --server http://localhost:8001 \\
        --workers 4

Output: <out>/annotated.json and <out>/generation_meta.json; default out is
$D2D_OUT_DIR/generalization/<model>_<bench>_vllm. Re-running resumes from annotated.json.
"""

import json
import math
import sys
import time
import threading
import argparse
import requests
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2d.paths                     import out_dir
from d2d.pipeline.load_data         import load_benchmark
from d2d.pipeline.extract_entropy   import segment_steps, compute_entropy_features
from d2d.pipeline.annotate_collapse import (detect_collapse, first_collapse_step,
                                            detect_flow_defects, first_flow_defect_step,
                                            extract_final_answer, score_answer)

# ── Args ──────────────────────────────────────────────────────────────────────

_p = argparse.ArgumentParser()
_p.add_argument("--model",    required=True)
_p.add_argument("--bench",    default="math500",
                choices=["math500", "arc_challenge", "gsm8k", "theoremqa", "mbpp", "gpqa_diamond"])
_p.add_argument("--n",        type=int, default=1000)
_p.add_argument("--max_tok",  type=int, default=4096)
_p.add_argument("--server",   default="http://localhost:8000")
_p.add_argument("--temperature", type=float, default=0.0)
_p.add_argument("--seed",     type=int, default=42)
_p.add_argument("--out",      default=None,
                help="Output directory (default: $D2D_OUT_DIR/generalization/<model>_<bench>_vllm)")
_p.add_argument("--workers",  type=int, default=4,
                help="Concurrent vLLM requests (default: 4)")
_p.add_argument("--top_logprobs", type=int, default=20,
                help="Top-k logprobs for entropy approximation (default: 20)")
_args, _ = _p.parse_known_args()

MODEL_ID   = _args.model
MODEL_KEY  = MODEL_ID.split("/")[-1].lower().replace("-", "_")
BENCH      = _args.bench
OUT_DIR    = Path(_args.out) if _args.out else \
             out_dir(sub="generalization") / f"{MODEL_KEY}_{BENCH}_vllm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = OUT_DIR / "annotated.json"

# Thread-safe state
_lock      = threading.Lock()
_results   = []          # written under _lock
_n_done    = 0
_n_correct = 0
_t_start   = 0.0


# ── vLLM generation ───────────────────────────────────────────────────────────

def check_server(server_url: str) -> bool:
    try:
        r = requests.get(f"{server_url}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def vllm_generate_with_logprobs(prompt: str,
                                 server_url: str,
                                 model_id: str,
                                 max_tokens: int,
                                 temperature: float,
                                 top_k: int) -> tuple:
    """
    Call vLLM with top_logprobs=top_k.

    Returns (text, tokens, token_entropies) where:
      text            -- generated text (string)
      tokens          -- list of string tokens
      token_entropies -- per-token approximate Shannon entropy from top-k logprobs
    """
    payload = {
        "model":       model_id,
        "messages":    [{"role": "user", "content": prompt}],
        "max_tokens":  max_tokens,
        "temperature": temperature,
        "seed":        _args.seed,
        "logprobs":    True,
        "top_logprobs": top_k,
    }
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{server_url}/v1/chat/completions",
                json=payload, timeout=360
            )
            resp.raise_for_status()
            data    = resp.json()
            text    = data["choices"][0]["message"]["content"]
            lp_content = data["choices"][0].get("logprobs", {}).get("content") or []

            tokens, token_entropies = [], []
            for lp_tok in lp_content:
                tokens.append(lp_tok["token"])
                top_lps = lp_tok.get("top_logprobs") or []
                if top_lps:
                    probs = [math.exp(x["logprob"]) for x in top_lps]
                    p_sum = sum(probs)
                    if p_sum > 1e-12:
                        probs = [p / p_sum for p in probs]
                    H = -sum(p * math.log(p + 1e-12) for p in probs)
                else:
                    H = 0.0
                token_entropies.append(H)

            return text, tokens, token_entropies
        except Exception as e:
            if attempt == 2:
                raise
            print(f"      [retry {attempt+1}/3] {e}", flush=True)
            time.sleep(2)
    return "", [], []


# ── Per-record worker ──────────────────────────────────────────────────────────

def process_one(rec, global_idx, n_total):
    """Generate and annotate a single record. Thread-safe."""
    prompt = rec["prompt"]

    t0 = time.time()
    try:
        text, tokens, tok_ent = vllm_generate_with_logprobs(
            prompt, _args.server, MODEL_ID,
            max_tokens=_args.max_tok,
            temperature=_args.temperature,
            top_k=_args.top_logprobs,
        )
    except Exception as e:
        print(f"  [vLLM error for {rec['id']}]: {e}", flush=True)
        text, tokens, tok_ent = "", [], []
    t_gen = time.time() - t0

    n_chars         = len(text)
    possibly_trunc  = n_chars > 3.5 * _args.max_tok

    # Segment into steps and compute entropy features
    steps         = []
    step_entropies = []
    features      = []
    if tokens and tok_ent:
        try:
            ent_steps      = segment_steps(tokens, tok_ent, boundary="sentence")
            step_entropies = [s["mean_entropy"] for s in ent_steps]
            ent_feats      = compute_entropy_features(step_entropies, window=5)
            for j, es in enumerate(ent_steps):
                steps.append(es)
                ef = ent_feats[j] if j < len(ent_feats) else [None] * 7
                features.append({
                    "H_s":     ef[0], "dH_s": ef[1], "sigma2_s": ef[3],
                    "v_s":     None,  "c_s":  None,   "e_s":      None,
                })
        except Exception as e:
            print(f"  [entropy segmentation failed for {rec['id']}]: {e}", flush=True)

    predicted = extract_final_answer(text, rec["benchmark"])
    correct   = bool(score_answer(predicted, rec["gold"], rec["benchmark"]))

    collapse_onset    = None
    flow_defect_onset = None
    if step_entropies:
        flags         = detect_collapse(step_entropies, theta_L=1.0, theta_H=3.5,
                                        eps1=0.05, delta=0.1, k_osc=3, window=5)
        collapse_onset = first_collapse_step(flags)

    result = {
        "id":                 rec["id"],
        "benchmark":          rec["benchmark"],
        "question":           rec["question"],
        "gold":               rec["gold"],
        "prompt":             prompt,
        "generation":         text,
        "predicted":          predicted,
        "correct":            correct,
        "n_chars":            n_chars,
        "possibly_truncated": possibly_trunc,
        "steps":              steps,
        "step_entropies":     step_entropies,
        "features":           features,
        "layer_indices":      None,
        "collapse_onset":     collapse_onset,
        "flow_defect_onset":  flow_defect_onset,
        "generation_meta": {
            "model_id":    MODEL_ID,
            "server":      _args.server,
            "temperature": _args.temperature,
            "max_tokens":  _args.max_tok,
            "seed":        _args.seed,
            "t_gen_s":     round(t_gen, 2),
            "two_pass":    False,
            "entropy_from": f"top_logprobs_{_args.top_logprobs}",
        },
    }

    with _lock:
        _results.append(result)
        global _n_done, _n_correct
        _n_done   += 1
        _n_correct += int(correct)
        rate = (time.time() - _t_start) / _n_done
        eta  = (n_total - _n_done) * rate
        sym  = "+" if correct else "x"
        print(f"[{_n_done}/{n_total}] {rec['id']}  {sym}  "
              f"steps={len(steps)}  chars={n_chars}  "
              f"trunc={'Y' if possibly_trunc else 'N'}  "
              f"t_gen={t_gen:.1f}s  acc={_n_correct/_n_done:.1%}  ETA={eta/3600:.1f}h",
              flush=True)
        with open(CHECKPOINT, "w") as f:
            json.dump(_results, f, indent=2)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _t_start

    print("=" * 65)
    print(f"D2D chain generation (vLLM concurrent)")
    print(f"  Model:   {MODEL_ID}")
    print(f"  Bench:   {BENCH}  n={_args.n}")
    print(f"  Server:  {_args.server}")
    print(f"  Temp:    {_args.temperature}  max_tok={_args.max_tok}")
    print(f"  Workers: {_args.workers}  top_logprobs={_args.top_logprobs}")
    print("=" * 65)

    if not check_server(_args.server):
        sys.exit(
            f"\nERROR: vLLM server not reachable at {_args.server}\n"
            f"Start it with:\n"
            f"  python -m vllm.entrypoints.openai.api_server \\\n"
            f"      --model {MODEL_ID} --max-model-len 32768 \\\n"
            f"      --dtype bfloat16 --port 8001\n"
        )
    print(f"vLLM server OK at {_args.server}\n")

    records = load_benchmark(BENCH, n_samples=_args.n, seed=_args.seed)
    print(f"Loaded {len(records)} problems")

    # Resume from checkpoint
    if CHECKPOINT.exists():
        existing  = json.load(open(CHECKPOINT))
        done_ids  = {r["id"] for r in existing}
        _results.extend(existing)
        global _n_done, _n_correct
        _n_done   = len(existing)
        _n_correct = sum(r["correct"] for r in existing)
        records   = [r for r in records if r["id"] not in done_ids]
        print(f"Resuming: {_n_done} done, {len(records)} remaining  "
              f"acc={_n_correct/_n_done:.1%}" if _n_done else "")

    if not records:
        print("All records already done.")
        return

    _t_start = time.time()
    n_total  = _args.n

    with ThreadPoolExecutor(max_workers=_args.workers) as pool:
        futs = {
            pool.submit(process_one, rec, i, n_total): rec
            for i, rec in enumerate(records)
        }
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"  [worker error]: {e}", flush=True)

    print("\n" + "=" * 65)
    n_done  = len(_results)
    acc     = sum(r["correct"] for r in _results) / n_done
    n_trunc = sum(r.get("possibly_truncated", False) for r in _results)
    print(f"Done: {n_done} traces  accuracy={acc:.1%}  "
          f"possibly_truncated={n_trunc}")
    print(f"Output: {CHECKPOINT}")
    print("=" * 65)

    meta = {
        "model_id":       MODEL_ID,
        "benchmark":      BENCH,
        "n":              n_done,
        "accuracy":       float(acc),
        "max_new_tokens": _args.max_tok,
        "temperature":    _args.temperature,
        "two_pass_hf":    False,
        "entropy_from":   f"top_logprobs_{_args.top_logprobs}",
        "workers":        _args.workers,
        "possibly_truncated": n_trunc,
        "created_utc":    datetime.now(timezone.utc).isoformat(),
    }
    with open(OUT_DIR / "generation_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
