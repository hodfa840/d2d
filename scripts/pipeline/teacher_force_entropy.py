"""
Teacher-forced step entropies for vLLM chains whose step segmentation is missing.

Used for the R1-Distill-Qwen-7B / TheoremQA setting: the vLLM run captured logprobs,
but some chains came back without steps (15 of 500). This script:
  1. Loads the already-generated text from annotated.json
  2. Does teacher forcing (forward pass only, no sampling) on prompt + generation to get
     the full-vocabulary per-token entropy (sequences truncated at 16,384 tokens)
  3. Segments into steps (. ! ? or newline) and computes entropy features, for every
     chain that has no step_entropies yet (chains that have them are left unchanged)
  4. Writes annotated_entropy.json next to the input (the input is not modified);
     this file is the released TheoremQA setting
  5. Prints an in-sample entropy-threshold baseline (Youden threshold on all chains)
     and writes it to entropy_baseline.json

Example (requires a GPU):
  python -u scripts/pipeline/teacher_force_entropy.py \\
      --in $D2D_OUT_DIR/generalization/deepseek_r1_distill_qwen_7b_theoremqa_vllm/annotated.json
"""

import json, re, math, sys, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2d.paths import out_dir
from d2d.pipeline.extract_entropy import segment_steps, compute_entropy_features
from d2d.pipeline.annotate_collapse import detect_collapse, first_collapse_step

SETTING_DIR = "deepseek_r1_distill_qwen_7b_theoremqa_vllm"   # under $D2D_OUT_DIR/generalization
MODEL_ID    = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
BATCH_SIZE  = 4      # chains per forward pass
MAX_TOKENS  = 16384  # truncate at 16K tokens to avoid OOM on longest chains
WINDOW      = 5


def load_model(model_id=MODEL_ID):
    print(f"Loading {model_id} in fp16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"  GPU memory after load: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
    return model, tok


def teacher_force_entropy(model, tok, prompt_text, gen_text, max_tokens=MAX_TOKENS):
    """
    Compute per-token entropy for the generated text using teacher forcing.
    Returns: (tokens: list[str], token_entropies: list[float])
    Both lists cover only the generation portion (not the prompt).
    """
    full_text = prompt_text + gen_text
    enc = tok(full_text, return_tensors="pt", truncation=True,
               max_length=max_tokens, add_special_tokens=True)
    prompt_enc = tok(prompt_text, return_tensors="pt", add_special_tokens=True)
    n_prompt = prompt_enc["input_ids"].shape[1]

    input_ids = enc["input_ids"].to(model.device)  # (1, total_len)
    total_len = input_ids.shape[1]

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
        # logits: (1, total_len, vocab_size) — logit at pos i predicts token i+1
        logits = out.logits[0]  # (total_len, vocab_size)

    # For generation tokens: positions n_prompt-1 .. total_len-2 predict tokens n_prompt .. total_len-1
    gen_start = n_prompt - 1
    gen_end   = total_len - 1

    if gen_start >= gen_end:
        return [], []

    gen_logits = logits[gen_start:gen_end].float()   # (n_gen, vocab)
    log_probs  = F.log_softmax(gen_logits, dim=-1)
    probs      = log_probs.exp()
    H = -(probs * log_probs).sum(dim=-1).cpu().numpy()   # (n_gen,)

    gen_ids = input_ids[0, n_prompt:].cpu().tolist()
    tokens  = [tok.decode([tid]) for tid in gen_ids]

    return tokens, H.tolist()


def batch_teacher_force(model, tok, records, batch_size=BATCH_SIZE):
    """Process all records; update step_entropies and features in-place."""
    n = len(records)
    for i in range(0, n, batch_size):
        batch = records[i:i+batch_size]
        print(f"  [{i+1}–{min(i+batch_size, n)}/{n}]", end=" ", flush=True)

        for rec in batch:
            if rec.get("step_entropies"):
                print("skip(already done)", end=" ", flush=True)
                continue

            tokens, tok_ent = teacher_force_entropy(
                model, tok, rec["prompt"], rec["generation"])

            if not tokens:
                print("skip(empty)", end=" ", flush=True)
                continue

            try:
                ent_steps = segment_steps(tokens, tok_ent, boundary="sentence")
                step_entropies = [s["mean_entropy"] for s in ent_steps]
                ent_feats      = compute_entropy_features(step_entropies, window=WINDOW)
                steps_out = []
                feats_out = []
                for j, es in enumerate(ent_steps):
                    steps_out.append({
                        "text":          es["text"],
                        "mean_entropy":  es["mean_entropy"],
                        "v_s": None, "c_s": None, "e_s": None,
                    })
                    ef = ent_feats[j] if j < len(ent_feats) else [None]*7
                    feats_out.append({
                        "H_s":    ef[0], "dH_s":  ef[1], "sigma2_s": ef[3],
                        "v_s":    None,  "c_s":   None,   "e_s":      None,
                    })
                rec["steps"]          = steps_out
                rec["step_entropies"] = step_entropies
                rec["features"]       = feats_out

                if step_entropies:
                    flags = detect_collapse(step_entropies, theta_L=1.0, theta_H=3.5,
                                            eps1=0.05, delta=0.1, k_osc=3, window=5)
                    rec["collapse_onset"] = first_collapse_step(flags)
                print(f"n_steps={len(ent_steps)}", end=" ", flush=True)
            except Exception as e:
                print(f"ERR({e})", end=" ", flush=True)

        print(flush=True)
    return records


def eval_entropy_baseline(records, pcts=range(1, 99)):
    """Sweep entropy threshold percentiles; return Youden AA and TPR/FPR."""
    Hs_all  = [H for r in records for H in r.get("step_entropies", [])]
    correct = [r for r in records if     r.get("correct")]
    wrong   = [r for r in records if not r.get("correct")]
    if not Hs_all:
        return None

    best_aa, best_tpr, best_fpr, best_pct = -1, 0, 0, 0
    for pct in pcts:
        thr = float(np.percentile(Hs_all, pct))

        def aborted(r, ht=thr):
            Hs = r.get("step_entropies", [])
            return any(i >= 2 and H > ht for i, H in enumerate(Hs))

        tpr = sum(1 for r in wrong   if aborted(r)) / max(len(wrong),   1)
        fpr = sum(1 for r in correct if aborted(r)) / max(len(correct), 1)
        aa  = tpr - fpr
        if aa > best_aa:
            best_aa, best_tpr, best_fpr, best_pct = aa, tpr, fpr, pct
    return {"aa": best_aa, "tpr": best_tpr, "fpr": best_fpr, "pct": best_pct}


def main():
    ap = argparse.ArgumentParser(description="Teacher-forced step entropies for vLLM chains.")
    ap.add_argument("--in", dest="inp", default=None,
                    help=f"annotated.json (default: $D2D_OUT_DIR/generalization/{SETTING_DIR}/annotated.json)")
    ap.add_argument("--out", default=None,
                    help="output file (default: annotated_entropy.json next to --in)")
    ap.add_argument("--model", default=MODEL_ID, help="HF model id that generated the chains")
    args = ap.parse_args()
    DATA_PATH = Path(args.inp) if args.inp else out_dir(sub="generalization") / SETTING_DIR / "annotated.json"
    OUT_PATH  = Path(args.out) if args.out else DATA_PATH.with_name("annotated_entropy.json")

    print(f"Loading data from {DATA_PATH} ...", flush=True)
    records = json.loads(DATA_PATH.read_text())
    print(f"  n={len(records)}, n_correct={sum(r['correct'] for r in records)}", flush=True)

    # Check if output already partially exists
    if OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text())
        done_ids = {r["id"] for r in existing if r.get("step_entropies")}
        for rec in records:
            if rec["id"] in done_ids:
                ex = next(e for e in existing if e["id"] == rec["id"])
                rec["steps"]          = ex["steps"]
                rec["step_entropies"] = ex["step_entropies"]
                rec["features"]       = ex["features"]
        n_done = sum(1 for r in records if r.get("step_entropies"))
        print(f"  Resuming: {n_done}/{len(records)} already have entropy", flush=True)

    n_need = sum(1 for r in records if not r.get("step_entropies"))
    if n_need > 0:
        model, tok = load_model(args.model)
        print(f"\nComputing entropy for {n_need} chains ...", flush=True)
        records = batch_teacher_force(model, tok, records)
        del model
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"\nSaved → {OUT_PATH}", flush=True)

    # Evaluate entropy baseline
    n_with = sum(1 for r in records if r.get("step_entropies"))
    print(f"\nChains with entropy: {n_with}/{len(records)}", flush=True)
    result = eval_entropy_baseline(records)
    if result:
        print(f"\nEntropy baseline (Youden threshold on all eval data):")
        print(f"  AA  = {result['aa']*100:+.1f}%")
        print(f"  TPR = {result['tpr']*100:.1f}%")
        print(f"  FPR = {result['fpr']*100:.1f}%")
        print(f"  Threshold percentile: {result['pct']}")
        out_res = OUT_PATH.parent / "entropy_baseline.json"
        out_res.write_text(json.dumps(result, indent=2))
        print(f"  Saved → {out_res}", flush=True)
    else:
        print("No entropy data available for evaluation.", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
