"""
Primary run: DS-Math-7B-RL on MATH-Hard, 1,000 questions per seed.

Same extraction as generate_hf.py (EntropyCapture + LaminarCapture hooks during greedy
decoding, steps split at . ! ? or newline, then answer scoring and collapse / flow-defect
annotation), with the configuration fixed in CFG below. The prompt is the bare user turn
passed through the tokenizer's chat template. Finishes with the AUROC / flow statistics
report (d2d.pipeline.score_steps).

Reproducibility:
  - Full config + env saved to <out_dir>/config.json before any computation
  - Dataset record IDs saved to <out_dir>/record_ids.json
  - Fixed seed throughout (data shuffle, torch, numpy, random)
  - Checkpoint after every batch; re-run the same command to resume

Paper runs: --seed 42 and --seed 43 (the research code had one copy of this script per
seed that differed only in the seed and the output directory). The 2,000-chain primary set
is the two annotated.json files concatenated, seed 42 first
(scripts/pipeline/merge_annotated.py). The seed-43 run used --max_new_tokens 3900 (the
default here). The seed-42 run was resumed under different caps: its config.json records
3000, and its first 500 chains run up to 8192 tokens.

Output: <out_dir>/{config.json, record_ids.json, annotated.json, auroc_results.json,
flow_stats.json}; default out_dir is $D2D_OUT_DIR/primary/seed<seed>.

Example (requires a GPU):
  python -u scripts/pipeline/generate_primary.py --seed 42
  python -u scripts/pipeline/generate_primary.py --seed 43
"""

import sys
import json
import time
import random
import argparse
import platform
import subprocess
import numpy as np
import torch
import transformers
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from d2d.paths import out_dir
from d2d.pipeline.load_data import load_benchmark
from d2d.pipeline.extract_entropy import load_model, segment_steps, compute_entropy_features
from d2d.pipeline.extract_flow import (process_record_flow, get_layer_indices,
                                       generate_batch_with_flow, aggregate_step_flow)
from d2d.pipeline.annotate_collapse import (
    detect_collapse, first_collapse_step,
    detect_flow_defects, first_flow_defect_step,
    extract_final_answer, score_answer,
)
from d2d.pipeline.score_steps import full_report

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Primary DS-Math-7B-RL / MATH-Hard run.")
parser.add_argument("--seed", type=int, default=42,
                    help="Data shuffle + RNG seed (paper: 42 and 43)")
parser.add_argument("--max_new_tokens", type=int, default=3900,
                    help="Generation cap (default 3900)")
parser.add_argument("--out_dir", default=None,
                    help="Output directory (default: $D2D_OUT_DIR/primary/seed<seed>)")
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────
# The settings described in the paper's experimental design.

CFG = {
    # Model
    "model_name":     "deepseek-ai/deepseek-math-7b-rl",
    "load_in_4bit":   False,
    # Data
    "benchmark":      "math500",
    "n_samples":      1000,
    "seed":           args.seed,
    # Generation
    "max_new_tokens": args.max_new_tokens,   # DeepSeek-Math-7B-RL max context = 4096; prompt ~100t
    "step_boundary":  "sentence",
    "batch_size":     4,           # examples processed per model.generate call
    # Flow extraction
    "flow_k":         4,          # number of sampled layers
    # Entropy feature window
    "window_size":    5,
    # Entropy collapse thresholds (for annotate_collapse)
    "theta_L": 1.0,
    "theta_H": 3.5,
    "eps1":    0.05,
    "delta":   0.1,
    "k_osc":   3,
}

OUT_DIR = Path(args.out_dir) if args.out_dir else out_dir(sub="primary") / f"seed{args.seed}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def collect_env():
    """Snapshot environment for reproducibility."""
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python":         platform.python_version(),
        "platform":       platform.platform(),
        "torch":          torch.__version__,
        "transformers":   transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices":   torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        info["cuda_device_names"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            cwd=Path(__file__).parent,
        ).decode().strip()
        info["git_commit"] = git_hash
    except Exception:
        info["git_commit"] = "unavailable"
    return info


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def annotate_record(rec, cfg):
    """Add correctness + collapse + flow defect onset to an extracted record."""
    predicted = extract_final_answer(rec["generation"], rec["benchmark"])
    correct   = bool(score_answer(predicted, rec["gold"], rec["benchmark"]))

    collapse_flags = detect_collapse(
        rec["step_entropies"],
        theta_L=cfg["theta_L"], theta_H=cfg["theta_H"],
        eps1=cfg["eps1"], delta=cfg["delta"],
        k_osc=cfg["k_osc"], window=cfg["window_size"],
    )
    collapse_onset = first_collapse_step(collapse_flags)
    if collapse_onset is not None:
        if   collapse_flags["fix"][collapse_onset]:  ctype = "fix"
        elif collapse_flags["diff"][collapse_onset]: ctype = "diff"
        elif collapse_flags["osc"][collapse_onset]:  ctype = "osc"
        else:                                         ctype = "none"
    else:
        ctype = "none"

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

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("D2D primary run — Full Flow Feature Extraction")
    print("=" * 70)
    sys.stdout.flush()

    set_seeds(CFG["seed"])

    # ── Env + config ──────────────────────────────────────────────────────────
    env = collect_env()
    config_record = {"cfg": CFG, "env": env}
    print(f"Model:        {CFG['model_name']}")
    print(f"Benchmark:    {CFG['benchmark']}  N={CFG['n_samples']}  seed={CFG['seed']}")
    print(f"Torch:        {env['torch']}  |  Transformers: {env['transformers']}")
    print(f"CUDA:         {env['cuda_available']} ({env['cuda_devices']} device(s))")
    print(f"Git:          {env['git_commit']}")

    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(config_record, f, indent=2)
    print(f"Config saved → {OUT_DIR}/config.json")
    sys.stdout.flush()

    # ── Load dataset ──────────────────────────────────────────────────────────
    records = load_benchmark(CFG["benchmark"], n_samples=CFG["n_samples"], seed=CFG["seed"])
    print(f"\nLoaded {len(records)} records")

    with open(OUT_DIR / "record_ids.json", "w") as f:
        json.dump([r["id"] for r in records], f, indent=2)
    print(f"Record IDs saved → {OUT_DIR}/record_ids.json")
    sys.stdout.flush()

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\nLoading {CFG['model_name']}...")
    t0 = time.time()
    model, tokenizer = load_model(CFG["model_name"], load_in_4bit=CFG["load_in_4bit"])
    print(f"Model loaded in {time.time()-t0:.1f}s")

    layer_indices = get_layer_indices(model, k=CFG["flow_k"])
    print(f"Layer indices: {layer_indices}")

    config_record["layer_indices"] = layer_indices
    with open(OUT_DIR / "config.json", "w") as f:
        json.dump(config_record, f, indent=2)
    sys.stdout.flush()

    # ── Resume checkpoint ─────────────────────────────────────────────────────
    checkpoint = OUT_DIR / "annotated.json"
    results = []
    if checkpoint.exists():
        with open(checkpoint) as f:
            results = json.load(f)
        done_ids = {r["id"] for r in results}
        records  = [r for r in records if r["id"] not in done_ids]
        print(f"\nResuming: {len(results)} done, {len(records)} remaining")
    else:
        print(f"\nStarting fresh: {len(records)} examples to process")
    sys.stdout.flush()

    # ── Extraction loop (batched) ─────────────────────────────────────────────
    t_start    = time.time()
    batch_size = CFG.get("batch_size", 1)

    # Collect records into batches
    batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]

    for batch in batches:
        t_batch = time.time()
        prompts = [r["prompt"] for r in batch]

        # Generate all prompts in this batch simultaneously
        batch_outputs = generate_batch_with_flow(
            model, tokenizer, prompts,
            layer_indices=layer_indices,
            max_new_tokens=CFG["max_new_tokens"],
        )

        t_elapsed_batch = time.time() - t_batch

        for i, (rec, (text, tokens, token_entropies, token_flow)) in enumerate(
            zip(batch, batch_outputs)
        ):
            global_n = len(results) + 1
            print(f"\n[{global_n}/{CFG['n_samples']}] {rec['id']}", flush=True)

            # Build extracted record (mirrors process_record_flow output structure)
            boundary       = CFG.get("step_boundary", "sentence")
            ent_steps      = segment_steps(tokens, token_entropies, boundary=boundary)
            step_entropies = [s["mean_entropy"] for s in ent_steps]
            entropy_feats  = compute_entropy_features(
                step_entropies, window=CFG.get("window_size", 5)
            )
            flow_steps = aggregate_step_flow(tokens, token_flow, boundary=boundary)

            n_steps = min(len(ent_steps), len(flow_steps))
            combined_steps = []
            for j in range(n_steps):
                combined_steps.append({
                    **ent_steps[j],
                    "v_s": flow_steps[j]["v_s"],
                    "c_s": flow_steps[j]["c_s"],
                    "e_s": flow_steps[j]["e_s"],
                })

            combined_features = []
            for j in range(n_steps):
                ef = entropy_feats[j] if j < len(entropy_feats) else [None] * 7
                combined_features.append({
                    "H_s": ef[0], "dH_s": ef[1], "sigma2_s": ef[3],
                    "v_s": flow_steps[j]["v_s"] if j < len(flow_steps) else None,
                    "c_s": flow_steps[j]["c_s"] if j < len(flow_steps) else None,
                    "e_s": flow_steps[j]["e_s"] if j < len(flow_steps) else None,
                })

            extracted = {
                "id": rec["id"], "benchmark": rec["benchmark"],
                "question": rec["question"], "gold": rec["gold"],
                "generation": text, "steps": combined_steps,
                "step_entropies": step_entropies, "features": combined_features,
                "layer_indices": layer_indices,
            }
            annotated = annotate_record(extracted, CFG)
            t_per_ex  = t_elapsed_batch / len(batch)

            v_m = step_means(annotated["steps"], "v_s")
            c_m = step_means(annotated["steps"], "c_s")
            e_m = step_means(annotated["steps"], "e_s")
            sym = "+" if annotated["correct"] else "x"
            print(
                f"  {sym} steps={len(annotated['steps'])}  "
                f"v={v_m:.1f}  c={c_m:.4f}  e={e_m:.1f}  "
                f"ent_onset={annotated['collapse_onset']}  "
                f"flow_onset={annotated['flow_defect_onset']}  "
                f"t={t_per_ex:.1f}s",
                flush=True,
            )

            results.append(annotated)

        # Checkpoint after each batch
        with open(checkpoint, "w") as f:
            json.dump(results, f, indent=2)

        done      = len(results)
        rate      = (time.time() - t_start) / done
        remaining = (CFG["n_samples"] - done) * rate
        print(f"  ETA: {remaining/3600:.1f}h ({rate:.1f}s/example)  "
              f"[batch_size={batch_size}]", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE")
    print("=" * 70)
    n_total   = len(results)
    n_correct = sum(r["correct"] for r in results)
    print(f"Accuracy: {n_correct}/{n_total} ({100*n_correct/n_total:.1f}%)")

    with open(OUT_DIR / "annotated.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {n_total} annotated records → {OUT_DIR}/annotated.json")
    sys.stdout.flush()

    # ── Full report: AUROC table + flow statistics ─────────────────────────────
    print("\nRunning full analysis (AUROC + flow statistics + verdict)...")
    full_report(results, out_dir=str(OUT_DIR))

    print(f"\nAll outputs in {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
