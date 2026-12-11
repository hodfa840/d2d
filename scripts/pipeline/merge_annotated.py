"""Concatenate annotated.json files from several generation runs into one setting.

Chains are kept in input order. With --dedup_by_id only the first chain with a given
"id" is kept. Record ids are "<benchmark>_<i>" (position in the shuffled sample), so they
are not unique across splits or seeds: two runs on different splits share ids.

Merged sets in the paper (no GPU needed):
  Primary DS-Math-7B-RL / MATH-Hard, 2,000 chains:
    --in primary/seed42/annotated.json primary/seed43/annotated.json
  DS-Math-7B-RL / MATH-Hard setting, 1,000 chains (generate_hf.py, seeds 43 and 44):
    --in <run seed 43>/annotated.json <run seed 44>/annotated.json
  Qwen2.5-7B-Instruct / ARC-C setting, 1,119 chains (generate_hf.py):
    --in <test run, n=1000>/annotated.json <train-split run, n=1119>/annotated.json --dedup_by_id
    Because the ids collide, this keeps the 1,000 test chains plus train chains 1000-1118.

Example:
  python scripts/pipeline/merge_annotated.py \\
      --in outputs/primary/seed42/annotated.json outputs/primary/seed43/annotated.json \\
      --out outputs/primary/merged/annotated.json
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Concatenate annotated.json files.")
    ap.add_argument("--in", dest="inp", nargs="+", required=True, help="annotated.json files, in order")
    ap.add_argument("--out", required=True, help="merged annotated.json")
    ap.add_argument("--dedup_by_id", action="store_true", help="keep only the first chain per id")
    args = ap.parse_args()

    chains, seen_ids = [], set()
    for src in args.inp:
        data = json.load(open(src))
        before = len(chains)
        for c in data:
            if args.dedup_by_id:
                cid = c.get("id", "")
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
            chains.append(c)
        print(f"Loaded {src}: +{len(chains) - before} chains (total {len(chains)})")

    n_correct = sum(1 for c in chains if c.get("correct") is True)
    print(f"Merged: {len(chains)} chains, {n_correct} correct, {len(chains) - n_correct} not correct")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(chains, open(out, "w"))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
