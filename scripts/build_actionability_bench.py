"""Build ActionabilityBench from the generation pipeline outputs (MATH-500 traces of five models).

Reads ``<gen-dir>/<source>/annotated.json`` for the five sources in d2d/actionability.py (DS-Math-7B-RL,
Qwen3-8B, Qwen2.5-7B-Instruct, Qwen3-30B-A3B, R1-Distill-Qwen-7B; produced by scripts/pipeline/), assigns
the correctness x length quadrants and writes the benchmark with its statistics. The released dataset
(``actionability_bench/*.parquet``) is the text-free version of this output
(``scripts/pipeline/to_parquet.py``).

Usage:
  python scripts/build_actionability_bench.py [--gen-dir outputs/generalization]
Output: <out-dir>/actionability_bench/actionability_bench.json and statistics.json
"""
from _common import parser

from d2d.actionability import build, QUADRANTS
from d2d.paths import out_dir

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--gen-dir", default=None, help="pipeline output directory (default: <out-dir>/generalization)")
    args = ap.parse_args()
    gen = args.gen_dir or out_dir(args.out_dir, "generalization")
    records, st = build(gen, out_dir(args.out_dir, "actionability_bench"))
    print(f"{st['total_traces']} traces, {st['n_problems']} problems, {st['n_models']} models; "
          f"median steps correct {st['length_thresholds']['correct_median_steps']:.0f}, "
          f"wrong {st['length_thresholds']['wrong_median_steps']:.0f}")
    for q in QUADRANTS:
        print(f"  {q:14s} {st['by_quadrant'][q]['n']:5d}")
