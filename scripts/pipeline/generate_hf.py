"""
Generate and annotate reasoning chains with HF transformers, capturing the step signals.

For each question: greedy decoding (batched, left-padded) with two hooks attached,
EntropyCapture (per-token entropy from the logits) and LaminarCapture (hidden states of
4 layers at depth L/8, L/4, L/2, 7L/8 giving v_s, c_s, e_s). Steps are segmented at
. ! ? or newline. Each chain is then scored and annotated (answer, correctness,
entropy-collapse onset, flow-defect onset). Uses each model's official prompt format
(see d2d.pipeline.load_data.MODEL_PROMPT_CONFIGS). Re-running the same command resumes
from annotated.json.

Paper settings produced with this script (seed 42, batch 4, greedy unless noted):
  DS-Math-7B-RL        GSM8K      --benchmark gsm8k --n_samples 1000 --max_new_tokens 3000
  DS-Math-7B-RL        MATH-Hard  two runs, --benchmark math500 --n_samples 500
                                  --max_new_tokens 8192 --seed 43 and --seed 44, concatenated
                                  (seed 43 first; scripts/pipeline/merge_annotated.py)
  Qwen2.5-7B-Instruct  MATH-Hard  --benchmark math500 --n_samples 1000 --max_new_tokens 3000
  Qwen2.5-7B-Instruct  ARC-C      --benchmark arc_challenge --n_samples 1000 --max_new_tokens 3000,
                                  plus a train-split run (--hf_split train --n_samples 1119
                                  --seed 123 --load_in_4bit --max_new_tokens 3000) merged with
                                  merge_annotated.py --dedup_by_id (1,119 chains)
  R1-Distill-Qwen-7B   MATH-Hard  --benchmark math500 --n_samples 1000 --max_new_tokens 8192
  R1-Distill-Qwen-7B   ARC-C      --benchmark arc_challenge --n_samples 1000 --max_new_tokens 3000
  R1-Distill-Qwen-7B   HumanEval  --benchmark humaneval --n_samples 164 --batch_size 2
                                  --max_new_tokens 3000
  Qwen3-8B             MATH-Hard  --benchmark math500 --n_samples 1000 --max_new_tokens 4096
                                  (thinking disabled)
  Qwen3-30B-A3B        MATH-Hard  --benchmark math500 --n_samples 1000 --max_new_tokens 8192
                                  (thinking disabled)
"math500" is the MATH-Hard benchmark (lighteval/MATH-Hard). The remaining settings were
generated with generate_vllm.py + add_flow_features.py, and the primary DS-Math-7B-RL
MATH-Hard set with generate_primary.py.

Output: <out_dir>/{config.json, record_ids.json, annotated.json, auroc_results.json,
flow_stats.json}; default out_dir is $D2D_OUT_DIR/generalization/<model>_<benchmark>.

Example (requires a GPU):
  python -u scripts/pipeline/generate_hf.py --model Qwen/Qwen2.5-7B-Instruct \\
      --benchmark math500 --n_samples 1000 --max_new_tokens 3000
"""

import sys, json, time, random, argparse, platform
import numpy as np
import torch
import transformers
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from d2d.paths import out_dir
from d2d.pipeline.load_data import load_benchmark
from d2d.pipeline.extract_entropy import load_model, segment_steps, compute_entropy_features
from d2d.pipeline.extract_flow import (
    process_record_flow, get_layer_indices,
    generate_batch_with_flow, aggregate_step_flow,
)
from d2d.pipeline.annotate_collapse import (
    detect_collapse, first_collapse_step,
    detect_flow_defects, first_flow_defect_step,
    extract_final_answer, score_answer,
)
from d2d.pipeline.score_steps import full_report

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True,
                    help="HuggingFace model ID")
parser.add_argument("--batch_size", type=int, default=4,
                    help="Generation batch size (auto-halves on OOM)")
parser.add_argument("--n_samples", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--benchmark", default="math500",
                    choices=["math500", "gsm8k", "arc_challenge", "humaneval"])
parser.add_argument("--load_in_4bit", action="store_true")
parser.add_argument("--max_new_tokens", type=int, default=3000)
parser.add_argument("--temperature", type=float, default=0.0,
                    help="Sampling temperature; 0 = greedy (default)")
parser.add_argument("--top_p", type=float, default=1.0)
parser.add_argument("--out_dir", default=None,
                    help="Output directory (default: $D2D_OUT_DIR/generalization/<model>_<benchmark>)")
parser.add_argument("--hf_split", default=None,
                    help="Override HuggingFace dataset split (e.g. 'train', 'validation')")
args = parser.parse_args()

# ── Per-model chat_template_kwargs (passed through to apply_chat_template) ────
_CT_KWARGS = {
    "Qwen/Qwen3-8B":       {"enable_thinking": False},
    "Qwen/Qwen3-30B-A3B":  {"enable_thinking": False},
}

# ── Config ────────────────────────────────────────────────────────────────────

CFG = {
    "model_name":          args.model,
    "load_in_4bit":        args.load_in_4bit,
    "benchmark":           args.benchmark,
    "n_samples":           args.n_samples,
    "seed":                args.seed,
    "max_new_tokens":      args.max_new_tokens,
    "batch_size":          args.batch_size,
    "step_boundary":       "sentence",
    "flow_k":              4,
    "window_size":         5,
    "theta_L": 1.0, "theta_H": 3.5, "eps1": 0.05, "delta": 0.1, "k_osc": 3,
    "temperature":         args.temperature,
    "top_p":               args.top_p,
    "do_sample":           args.temperature > 0.0,
    # model-specific template kwargs (e.g. disable thinking for Qwen3)
    "chat_template_kwargs": _CT_KWARGS.get(args.model, {}),
}

# Output dir: <D2D_OUT_DIR>/generalization/<model_short>_<benchmark>
MODEL_SHORT = args.model.split("/")[-1].replace("-", "_").lower()
if args.out_dir:
    OUT_DIR = Path(args.out_dir)
else:
    OUT_DIR = out_dir(sub="generalization") / f"{MODEL_SHORT}_{args.benchmark}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Helpers (same as generate_primary.py) ─────────────────────────────────────

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def annotate_record(rec, cfg):
    predicted = extract_final_answer(rec["generation"], rec["benchmark"])
    correct   = bool(score_answer(predicted, rec["gold"], rec["benchmark"]))

    collapse_flags = detect_collapse(
        rec["step_entropies"],
        theta_L=cfg["theta_L"], theta_H=cfg["theta_H"],
        eps1=cfg["eps1"], delta=cfg["delta"],
        k_osc=cfg["k_osc"], window=cfg["window_size"],
    )
    collapse_onset = first_collapse_step(collapse_flags)
    ctype = "none"
    if collapse_onset is not None:
        if   collapse_flags["fix"][collapse_onset]:  ctype = "fix"
        elif collapse_flags["diff"][collapse_onset]: ctype = "diff"
        elif collapse_flags["osc"][collapse_onset]:  ctype = "osc"

    flow_defect_onset = None
    if rec["steps"] and rec["steps"][0].get("v_s") is not None:
        defect_flags, _ = detect_flow_defects(rec["steps"])
        flow_defect_onset = first_flow_defect_step(defect_flags)

    return {
        **rec,
        "predicted":         predicted,
        "correct":           correct,
        "collapse_onset":    collapse_onset,
        "collapse_type":     ctype,
        "flow_defect_onset": flow_defect_onset,
    }


def step_means(steps, key):
    vals = [s[key] for s in steps if s.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _extract_one(text, tokens, token_entropies, token_flow, rec, cfg, layer_indices):
    """Post-process one generation result into the annotated record schema."""
    boundary = cfg.get("step_boundary", "sentence")
    ent_steps       = segment_steps(tokens, token_entropies, boundary=boundary)
    step_entropies  = [s["mean_entropy"] for s in ent_steps]
    entropy_features = compute_entropy_features(
        step_entropies,
        window=cfg.get("window_size", 5),
        vocab_size=cfg.get("vocab_size", 32000),
    )
    flow_steps      = aggregate_step_flow(tokens, token_flow, boundary=boundary)

    n_steps = min(len(ent_steps), len(flow_steps))
    combined_steps = []
    for i in range(n_steps):
        combined_steps.append({
            **ent_steps[i],
            "v_s": flow_steps[i]["v_s"],
            "c_s": flow_steps[i]["c_s"],
            "e_s": flow_steps[i]["e_s"],
        })

    combined_features = []
    for i in range(n_steps):
        ef = entropy_features[i] if i < len(entropy_features) else [None] * 7
        combined_features.append({
            "H_s":      ef[0],
            "dH_s":     ef[1],
            "sigma2_s": ef[3],
            "v_s":  flow_steps[i]["v_s"] if i < len(flow_steps) else None,
            "c_s":  flow_steps[i]["c_s"] if i < len(flow_steps) else None,
            "e_s":  flow_steps[i]["e_s"] if i < len(flow_steps) else None,
        })

    return {
        "id":           rec["id"],
        "benchmark":    rec["benchmark"],
        "question":     rec["question"],
        "gold":         rec["gold"],
        "prompt":       rec.get("prompt", ""),
        "generation":   text,
        "steps":        combined_steps,
        "step_entropies": step_entropies,
        "features":     combined_features,
        "layer_indices": layer_indices,
    }


def process_batch(model, tokenizer, batch_recs, cfg, layer_indices, batch_size=4):
    """
    Generate + extract flow for a batch of records.
    Retries with progressively smaller batches on OOM, falls back to batch=1.
    Returns list of extracted records (same length as batch_recs).
    """
    if not batch_recs:
        return []

    bs = min(batch_size, len(batch_recs))
    prompts       = [r["prompt"] for r in batch_recs]
    messages_list = [r.get("messages") for r in batch_recs]
    ct_kwargs     = cfg.get("chat_template_kwargs") or None

    while bs >= 1:
        try:
            results = generate_batch_with_flow(
                model, tokenizer,
                prompts=prompts,
                layer_indices=layer_indices,
                max_new_tokens=cfg.get("max_new_tokens", 3000),
                do_sample=cfg.get("do_sample", False),
                temperature=cfg.get("temperature", 1.0),
                top_p=cfg.get("top_p", 1.0),
                messages_list=messages_list if any(m is not None for m in messages_list) else None,
                chat_template_kwargs=ct_kwargs,
            )
            extracted = []
            for (text, tokens, ents, flow), rec in zip(results, batch_recs):
                extracted.append(
                    _extract_one(text, tokens, ents, flow, rec, cfg, layer_indices)
                )
            return extracted

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = bs // 2
            if bs < 1:
                raise
            print(f"  OOM — retrying with batch_size={bs}", flush=True)
            # Process in smaller sub-batches
            out = []
            for i in range(0, len(batch_recs), bs):
                sub = batch_recs[i:i+bs]
                out.extend(process_batch(model, tokenizer, sub, cfg, layer_indices, batch_size=bs))
            return out

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print(f"D2D chain generation (HF) — {args.model}")
    print("=" * 70)
    sys.stdout.flush()

    set_seeds(CFG["seed"])

    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch":         torch.__version__,
        "transformers":  transformers.__version__,
        "cuda_devices":  torch.cuda.device_count(),
    }
    config_record = {"cfg": CFG, "env": env}

    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(config_record, f, indent=2)

    records = load_benchmark(CFG["benchmark"], n_samples=CFG["n_samples"],
                             seed=CFG["seed"], model_name=CFG["model_name"],
                             split_override=args.hf_split)
    print(f"Loaded {len(records)} records")

    with open(OUT_DIR / "record_ids.json", "w") as f:
        json.dump([r["id"] for r in records], f, indent=2)

    print(f"\nLoading {CFG['model_name']}...")
    t0 = time.time()
    model, tokenizer = load_model(CFG["model_name"],
                                  load_in_4bit=CFG["load_in_4bit"])
    print(f"Model loaded in {time.time()-t0:.1f}s")
    CFG["vocab_size"] = len(tokenizer)

    layer_indices = get_layer_indices(model, k=CFG["flow_k"])
    print(f"Layer indices: {layer_indices}")

    config_record["layer_indices"] = layer_indices
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(config_record, f, indent=2)
    sys.stdout.flush()

    checkpoint = OUT_DIR / "annotated.json"
    results = []
    if checkpoint.exists():
        with open(checkpoint) as f:
            results = json.load(f)
        done_ids = {r["id"] for r in results}
        records  = [r for r in records if r["id"] not in done_ids]
        print(f"\nResuming: {len(results)} done, {len(records)} remaining")
    else:
        print(f"\nStarting fresh: {len(records)} examples")
    sys.stdout.flush()

    batch_size = CFG.get("batch_size", 4)
    print(f"Batch size: {batch_size}")
    t_start = time.time()
    i = 0
    while i < len(records):
        batch = records[i:i+batch_size]
        global_start = len(results) + 1
        ids_str = ", ".join(r["id"] for r in batch)
        print(f"\n[{global_start}-{global_start+len(batch)-1}/{CFG['n_samples']}] {ids_str}",
              flush=True)

        t_rec = time.time()
        extracted_batch = process_batch(model, tokenizer, batch, CFG,
                                        layer_indices, batch_size=batch_size)
        t_elapsed = time.time() - t_rec

        for extracted in extracted_batch:
            annotated = annotate_record(extracted, CFG)
            v_m = step_means(annotated["steps"], "v_s")
            c_m = step_means(annotated["steps"], "c_s")
            e_m = step_means(annotated["steps"], "e_s")
            sym = "+" if annotated["correct"] else "x"
            print(f"  {sym} {annotated['id']}  steps={len(annotated['steps'])}  "
                  f"v={v_m:.1f}  c={c_m:.4f}  e={e_m:.1f}  "
                  f"ent_onset={annotated['collapse_onset']}  "
                  f"flow_onset={annotated['flow_defect_onset']}", flush=True)
            results.append(annotated)

        with open(checkpoint, "w") as f:
            json.dump(results, f, indent=2)

        i += len(batch)
        done = len(results)
        rate = (time.time() - t_start) / done
        per_ex = t_elapsed / len(batch)
        print(f"  batch t={t_elapsed:.1f}s ({per_ex:.1f}s/ex)  "
              f"ETA: {(CFG['n_samples']-done)*rate/3600:.1f}h",
              flush=True)

    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE")
    n_total   = len(results)
    n_correct = sum(r["correct"] for r in results)
    print(f"Accuracy: {n_correct}/{n_total} ({100*n_correct/n_total:.1f}%)")

    with open(OUT_DIR / "annotated.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nRunning full analysis (AUROC + flow statistics + verdict)...")
    full_report(results, out_dir=str(OUT_DIR))

    print(f"\nAll outputs in {OUT_DIR}/")


if __name__ == "__main__":
    main()
