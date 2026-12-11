"""Per-step Math-Shepherd PRM abort scores for one setting (input of the PRM rows of Table 3).

For each chain the PRM reads "Question: <q>\\nAnswer:\\n" followed by the steps so far, each terminated by
the step tag " ки\\n" (context truncated to the last 2,048 tokens). The abort score of step s is
1 - P("+") from the softmax over the "+" / "-" logits at the last position.

Used for Qwen3-8B / GSM8K (Table 3). Needs the full pipeline output (annotated.json with question and step
texts; the released dataset is text-free) and a GPU (bf16, about 15 GB).

Example (requires a GPU):
  python scripts/pipeline/prm_score.py \\
      --in outputs/generalization/qwen3_8b_gsm8k_vllm/annotated.json \\
      --out outputs/prm/prm_scores_qwen3-8b__gsm8k.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2d.paths import out_dir  # noqa: E402

MAX_CTX_TOKENS = 2048
BATCH_SIZE = 16
GOOD_TOKEN, BAD_TOKEN = "+", "-"


def score_all_chains(records, tok, mdl, good_id, bad_id):
    n = len(records)
    questions = [r.get("question", r.get("prompt", "")) for r in records]
    steps_list = [[s.get("text", "") for s in r.get("steps", []) if s.get("text")] for r in records]
    ids = [r["id"] for r in records]
    max_steps = max(len(s) for s in steps_list)
    scores_by_id = {rid: [] for rid in ids}
    rolling = [tok.encode(f"Question: {questions[i]}\nAnswer:\n", add_special_tokens=False) for i in range(n)]
    for s in range(max_steps):
        active = [i for i in range(n) if s < len(steps_list[i])]
        if not active:
            break
        for i in active:
            new_toks = tok.encode(steps_list[i][s].strip() + " ки\n", add_special_tokens=False)
            rolling[i] = (rolling[i] + new_toks)[-MAX_CTX_TOKENS:]
        for bs in range(0, len(active), BATCH_SIZE):
            batch_idxs = active[bs:bs + BATCH_SIZE]
            seqs = [rolling[i] for i in batch_idxs]
            max_len = max(len(sq) for sq in seqs)
            padded = torch.zeros(len(seqs), max_len, dtype=torch.long).cuda()
            lengths = []
            for j, sq in enumerate(seqs):
                padded[j, :len(sq)] = torch.tensor(sq, dtype=torch.long)
                lengths.append(len(sq))
            attn = (padded != 0).long()
            with torch.no_grad():
                logits = mdl(padded, attention_mask=attn).logits
            for j, idx in enumerate(batch_idxs):
                lg = logits[j, lengths[j] - 1, [good_id, bad_id]].float()
                scores_by_id[ids[idx]].append(1.0 - torch.softmax(lg, dim=0)[0].item())
        if s % 10 == 0:
            print(f"  step {s}/{max_steps}, active={len(active)}", flush=True)
    return scores_by_id


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="annotated.json of the setting (with texts)")
    ap.add_argument("--out", default=None, help="output JSON (default: <out-dir>/prm/prm_scores.json)")
    ap.add_argument("--model", default=os.environ.get("PRM_MODEL_PATH", "peiyi9979/math-shepherd-mistral-7b-prm"))
    ap.add_argument("--local-files-only", action="store_true", help="load the PRM from the local HF cache only")
    args = ap.parse_args()
    records = json.load(open(args.inp))
    print(f"Chains: {len(records)}; loading PRM {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=args.local_files_only,
                                               torch_dtype=torch.bfloat16, device_map="cuda").eval()
    good_id = tok.encode(GOOD_TOKEN, add_special_tokens=False)[0]
    bad_id = tok.encode(BAD_TOKEN, add_special_tokens=False)[0]
    scores = score_all_chains(records, tok, mdl, good_id, bad_id)
    out = Path(args.out) if args.out else out_dir(None, "prm") / "prm_scores.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(scores, open(out, "w"))
    print("wrote", out)
