"""Convert a pipeline annotated.json into the released text-free parquet schema.

Kept: per-chain labels and IDs, per-step numeric signals (v_s, c_s, e_s, mean entropy,
token/char counts), step entropies, precomputed per-step features. Dropped: every text
field (question, prompt, generation, gold, predicted, step text) and per-token entropies.
question_id = sha1(question)[:16] keeps question-grouped CV possible. Record order is
preserved (chain_idx), so question-grouped folds match the released data. Columns that
are null for every chain are omitted. The written file is read back and checked against
the input.

This is the conversion used for the released Hugging Face dataset (trajectories/,
primary/). No GPU needed.

Example:
  python scripts/pipeline/to_parquet.py \\
      --in  outputs/generalization/qwen3_8b_math500/annotated.json \\
      --out data/trajectories/qwen3-8b__math-hard.parquet
"""
import argparse, hashlib, json, math
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

TOP = ["id", "problem_id", "benchmark", "model_key", "model_id", "quadrant", "correct", "possibly_truncated",
       "n_steps", "n_chars", "collapse_onset", "collapse_type", "flow_defect_onset", "layer_indices"]
TEXT = {"question", "prompt", "generation", "gold", "predicted"}
STEP_NUM = ["v_s", "c_s", "e_s", "mean_entropy"]


def num(x):
    return None if x is None else float(x)


def convert(recs):
    rows, feat_keys, dropped = [], set(), set()
    for r in recs:
        for f in r.get("features") or []:
            if isinstance(f, dict): feat_keys |= set(f)
    feat_keys = sorted(feat_keys)
    for i, r in enumerate(recs):
        dropped |= set(r) - set(TOP) - {"steps", "step_entropies", "features"}
        q = r.get("question")
        row = {"chain_idx": i, "question_id": hashlib.sha1(q.encode()).hexdigest()[:16] if isinstance(q, str) else None}
        for k in TOP:
            row[k] = r.get(k)
        steps = []
        for s in r.get("steps") or []:
            s = s if isinstance(s, dict) else {}
            d = {k: num(s.get(k)) for k in STEP_NUM}
            d["n_tokens"] = len(s["token_entropies"]) if isinstance(s.get("token_entropies"), list) else None
            d["n_chars"] = len(s["text"]) if isinstance(s.get("text"), str) else None
            steps.append(d)
        row["steps"] = steps
        row["step_entropies"] = [num(h) for h in (r.get("step_entropies") or [])]
        row["features"] = [{k: num(f.get(k)) for k in feat_keys} if isinstance(f, dict) else None
                           for f in (r.get("features") or [])]
        rows.append(row)
    return rows, feat_keys, sorted(dropped - TEXT)


def schema(feat_keys, rows):
    f64, i64 = pa.float64(), pa.int64()
    step_t = pa.struct([(k, f64) for k in STEP_NUM] + [("n_tokens", i64), ("n_chars", i64)])
    feat_t = pa.struct([(k, f64) for k in feat_keys]) if feat_keys else pa.struct([("_", f64)])
    types = {"chain_idx": i64, "question_id": pa.string(), "id": pa.string(), "problem_id": pa.string(),
             "benchmark": pa.string(), "model_key": pa.string(), "model_id": pa.string(), "quadrant": pa.string(),
             "correct": pa.bool_(), "possibly_truncated": pa.bool_(), "n_steps": i64, "n_chars": i64,
             "collapse_onset": i64, "collapse_type": pa.string(), "flow_defect_onset": i64,
             "layer_indices": pa.list_(i64), "steps": pa.list_(step_t), "step_entropies": pa.list_(f64),
             "features": pa.list_(feat_t)}
    order = ["chain_idx", "question_id"] + TOP + ["steps", "step_entropies", "features"]
    keep = [k for k in order if any(r.get(k) is not None for r in rows)]
    return pa.schema([(k, types[k]) for k in keep]), keep


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b): return True
    return a == b


def check(orig, path):
    back = pq.read_table(path).to_pylist()
    assert len(back) == len(orig)
    for r, b in zip(orig, back):
        assert b["correct"] == r.get("correct")
        assert len(b["steps"]) == len(r.get("steps") or []) and len(b["step_entropies"]) == len(r.get("step_entropies") or [])
        for s, t in zip(r.get("steps") or [], b["steps"]):
            for k in STEP_NUM:
                x = s.get(k); y = t[k]
                assert same(None if x is None else float(x), y), (k, x, y)
        for x, y in zip(r.get("step_entropies") or [], b["step_entropies"]):
            assert same(None if x is None else float(x), y)
    return len(back)


def write(recs, path):
    rows, fk, dropped = convert(recs)
    sch, keep = schema(fk, rows)
    tbl = pa.Table.from_pylist([{k: r.get(k) for k in keep} for r in rows], schema=sch)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, path, compression="zstd")
    n = check(recs, path)
    info = {"file": str(path), "n": n, "n_correct": int(sum(bool(r.get("correct")) for r in recs)),
            "size_mb": round(path.stat().st_size / 1e6, 2), "dropped_nontext_fields": dropped}
    print(json.dumps(info), flush=True)
    return info


def load(p):
    d = json.load(open(p)); return d if isinstance(d, list) else d.get("records", d)


def main():
    ap = argparse.ArgumentParser(description="annotated.json -> text-free parquet")
    ap.add_argument("--in", dest="inp", required=True, help="pipeline annotated.json")
    ap.add_argument("--out", required=True, help="output .parquet file")
    args = ap.parse_args()
    write(load(args.inp), Path(args.out))


if __name__ == "__main__":
    main()
