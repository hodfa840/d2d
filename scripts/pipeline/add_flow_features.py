"""
Post-hoc v_s/c_s/e_s annotation for vLLM-generated chains (teacher-forced hidden states).

vLLM generates tokens without hidden-state access; this script runs a
single HF forward pass on each existing prompt+generation text to recover
hidden states, computes v_s/c_s/e_s per step, and patches annotated.json
in place (a copy of the original is kept as annotated.json.bak_pre_flow).
Tokens are mapped to steps by the per-step token counts (len(token_entropies))
stored by generate_vllm.py. Layers default to get_layer_indices(model, k=4),
i.e. depth L/8, L/4, L/2, 7L/8, the same rule as the HF generation hooks.

Paper settings patched with this script (one model load per command):
  Qwen/Qwen3-8B (layers [4, 9, 18, 31]):
    qwen3_8b_gsm8k_vllm, qwen3_8b_arc_challenge_vllm, qwen3_8b_gpqa_diamond_vllm
  deepseek-ai/DeepSeek-R1-Distill-Llama-8B (layers [4, 8, 16, 28]):
    r1distill_llama8b_math500_vllm, r1distill_llama8b_gsm8k_vllm
  deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (layers [3, 7, 14, 24]):
    r1distill_mbpp_vllm  (patched by a copy of this procedure in the research code)
The R1-Distill-Qwen-7B / TheoremQA chains were not patched with this script.

Example (requires a GPU):
  G=$D2D_OUT_DIR/generalization
  python -u scripts/pipeline/add_flow_features.py --model Qwen/Qwen3-8B \\
      $G/qwen3_8b_gsm8k_vllm/annotated.json \\
      $G/qwen3_8b_arc_challenge_vllm/annotated.json \\
      $G/qwen3_8b_gpqa_diamond_vllm/annotated.json
"""
import argparse, json, sys, torch, numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2d.pipeline.extract_flow import _extract_flow_for_tokens, get_layer_indices

SAVE_EVERY = 20   # checkpoint the patched file every N chains


def extract_step_flow(model, tokenizer, record, layer_indices, device):
    prompt     = record.get("prompt", "")
    generation = record.get("generation", "")
    steps      = record.get("steps", [])

    if not generation or not steps:
        return steps

    prompt_ids = tokenizer(prompt, return_tensors="pt",
                           add_special_tokens=True).input_ids
    n_prompt   = prompt_ids.shape[1]

    full_ids = tokenizer(prompt + generation, return_tensors="pt",
                         add_special_tokens=True).input_ids.to(device)
    n_full   = full_ids.shape[1]
    n_gen    = n_full - n_prompt

    if n_gen <= 0:
        return steps

    with torch.no_grad():
        out = model(full_ids, output_hidden_states=True)

    # Pre-select the K layers; strip prompt tokens
    gen_hidden = [
        out.hidden_states[li + 1][0, n_prompt:, :].cpu()
        for li in layer_indices
    ]

    token_flow = _extract_flow_for_tokens(
        gen_hidden, list(range(len(layer_indices))), n_gen
    )

    patched_steps = []
    tok_cursor = 0
    for step in steps:
        n_tok = len(step.get("token_entropies", []))
        if n_tok == 0:
            patched_steps.append({**step, "v_s": None, "c_s": None, "e_s": None})
            continue
        slice_f = token_flow[tok_cursor: tok_cursor + n_tok]
        vs = [f["v"] for f in slice_f if f.get("v") is not None]
        cs = [f["c"] for f in slice_f if f.get("c") is not None]
        es = [f["e"] for f in slice_f if f.get("e") is not None]
        patched_steps.append({
            **step,
            "v_s": float(np.mean(vs)) if vs else None,
            "c_s": float(np.mean(cs)) if cs else None,
            "e_s": float(np.mean(es)) if es else None,
        })
        tok_cursor += n_tok

    return patched_steps


def patch_file(path, model, tokenizer, layer_indices, device):
    records = json.loads(path.read_text())
    print(f"  {len(records)} chains", flush=True)

    for i, rec in enumerate(records):
        patched = extract_step_flow(model, tokenizer, rec, layer_indices, device)
        records[i] = {**rec, "steps": patched, "layer_indices": layer_indices}

        if (i + 1) % SAVE_EVERY == 0 or (i + 1) == len(records):
            path.write_text(json.dumps(records, indent=2))
            n_vs = sum(1 for r in records[:i+1]
                       for s in r.get("steps", []) if s.get("v_s") is not None)
            total = sum(len(r.get("steps", [])) for r in records[:i+1])
            print(f"  [{i+1}/{len(records)}] v_s coverage: {n_vs}/{total} "
                  f"({100*n_vs/max(total,1):.1f}%)", flush=True)

    vs_total  = sum(1 for r in records for s in r.get("steps",[]) if s.get("v_s") is not None)
    all_steps = sum(len(r.get("steps",[])) for r in records)
    print(f"  Done. v_s coverage: {vs_total}/{all_steps} "
          f"({100*vs_total/max(all_steps,1):.1f}%)\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--model", required=True,
                    help="HF model id that generated the chains")
    ap.add_argument("--layer_indices", default=None,
                    help="Comma-separated layer indices (default: get_layer_indices(model, k=4))")
    ap.add_argument("paths", nargs="+", help="annotated.json files to patch in place")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = args.model

    print(f"\n{'='*60}")
    print(f"Model: {model_id}")
    print("Loading model...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    print("Model loaded.\n", flush=True)

    if args.layer_indices:
        layer_indices = [int(x) for x in args.layer_indices.split(",")]
    else:
        layer_indices = get_layer_indices(model, k=4)
    print(f"Layer indices: {layer_indices}")

    for p in args.paths:
        path = Path(p)
        if not path.exists():
            print(f"MISSING: {path}", flush=True)
            continue

        # Backup original if not already backed up
        backup = path.with_suffix(".json.bak_pre_flow")
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
            print(f"Backup → {backup.name}")

        print(f"Patching: {path.parent.name}/{path.name}", flush=True)
        patch_file(path, model, tokenizer, layer_indices, device)

    del model
    torch.cuda.empty_cache()
    print("All files patched.")


if __name__ == "__main__":
    main()
