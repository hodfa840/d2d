"""Load the released parquet files back into the record dicts used by every script.

Dataset layout (Hugging Face ``Hodfa71/d2d``, downloaded to ``$D2D_DATA_DIR``, default ``./data``)::

    settings.json                        manifest (setting, model, bench, paper keys, file, n, n_correct)
    trajectories/<setting>.parquet       one file per model/benchmark setting (16)
    trajectories_pre_hidden/*.parquet    five of them before the hidden-state pass (Table 2 D2D columns)
    primary/<name>.parquet               primary DS-Math-7B-RL / MATH-Hard sets (n=1000, n=2000)
    actionability_bench/*.parquet        ActionabilityBench (full and lite)

One parquet row is one chain, in the original record order. A record dict has

    chain_idx, id, benchmark, correct, possibly_truncated, n_chars, collapse_onset, collapse_type,
    flow_defect_onset, layer_indices,
    steps          list of dicts {v_s, c_s, e_s, mean_entropy, n_tokens, n_chars} (values may be None)
    step_entropies list of floats (may contain None and NaN, preserved as released)
    features       list of dicts {H_s, dH_s, sigma2_s, v_s, c_s, e_s}
    question_id    first 16 hex digits of sha1(question text)
    question       = question_id; question-grouped CV folds therefore match the original runs

No text is released (no question, prompt, generation, gold, predicted or step text).
"""
import json
from functools import lru_cache
from pathlib import Path

from .paths import data_dir

# The 16 settings of Table 2, in paper order: (model key, benchmark key).
SETTINGS = [
    ("DS-Math", "MATH-H"), ("DS-Math", "GSM8K"),
    ("Qwen2.5", "MATH-H"), ("Qwen2.5", "ARC-C"),
    ("R1-Qwen", "MATH-H"), ("R1-Qwen", "ARC-C"), ("R1-Qwen", "HumanEval"), ("R1-Qwen", "TheoremQA"),
    ("R1-Qwen", "MBPP"),
    ("Qwen3-8B", "MATH-H"), ("Qwen3-8B", "GSM8K"), ("Qwen3-8B", "ARC-C"), ("Qwen3-8B", "GPQA-Diam"),
    ("Qwen3-30B", "MATH-H"),
    ("R1-Llama", "MATH-H"), ("R1-Llama", "GSM8K"),
]
MODEL_NAMES = {"DS-Math": "DS-Math-7B-RL", "Qwen2.5": "Qwen2.5-7B-Instruct", "R1-Qwen": "R1-Distill-Qwen-7B",
               "Qwen3-8B": "Qwen3-8B", "Qwen3-30B": "Qwen3-30B-A3B", "R1-Llama": "R1-Distill-Llama-8B"}
BENCH_NAMES = {"MATH-H": "MATH-Hard", "GSM8K": "GSM8K", "ARC-C": "ARC-C", "HumanEval": "HumanEval",
               "TheoremQA": "TheoremQA", "MBPP": "MBPP", "GPQA-Diam": "GPQA-Diamond"}
# Design-freeze holdouts (marked with a diamond in Table 2).
HOLDOUT = {("Qwen3-8B", "ARC-C"), ("Qwen3-8B", "GPQA-Diam")}
# File names used when settings.json is absent (same as the manifest).
_DEFAULT_FILES = {
    ("DS-Math", "MATH-H"): "ds-math-7b-rl__math-hard", ("DS-Math", "GSM8K"): "ds-math-7b-rl__gsm8k",
    ("Qwen2.5", "MATH-H"): "qwen25-7b-instruct__math-hard", ("Qwen2.5", "ARC-C"): "qwen25-7b-instruct__arc-c",
    ("R1-Qwen", "MATH-H"): "r1-distill-qwen-7b__math-hard", ("R1-Qwen", "ARC-C"): "r1-distill-qwen-7b__arc-c",
    ("R1-Qwen", "HumanEval"): "r1-distill-qwen-7b__humaneval",
    ("R1-Qwen", "TheoremQA"): "r1-distill-qwen-7b__theoremqa", ("R1-Qwen", "MBPP"): "r1-distill-qwen-7b__mbpp",
    ("Qwen3-8B", "MATH-H"): "qwen3-8b__math-hard", ("Qwen3-8B", "GSM8K"): "qwen3-8b__gsm8k",
    ("Qwen3-8B", "ARC-C"): "qwen3-8b__arc-c", ("Qwen3-8B", "GPQA-Diam"): "qwen3-8b__gpqa-diamond",
    ("Qwen3-30B", "MATH-H"): "qwen3-30b-a3b__math-hard",
    ("R1-Llama", "MATH-H"): "r1-distill-llama-8b__math-hard", ("R1-Llama", "GSM8K"): "r1-distill-llama-8b__gsm8k",
}
# Settings whose Table 2 D2D columns were computed on the chains before the hidden-state pass
# (v_s, c_s, e_s absent); released as trajectories_pre_hidden/<setting>.parquet.
PRE_HIDDEN = {("Qwen3-8B", "GSM8K"), ("Qwen3-8B", "ARC-C"), ("Qwen3-8B", "GPQA-Diam"),
              ("R1-Llama", "MATH-H"), ("R1-Llama", "GSM8K")}
PRIMARY = {2000: "primary/ds-math-7b-rl__math-hard__n2000.parquet",
           1000: "primary/ds-math-7b-rl__math-hard__n1000.parquet"}


def setting_name(model, bench):
    return f"{MODEL_NAMES[model]}/{BENCH_NAMES[bench]}"


def read_manifest(root=None):
    """settings.json as a dict, or None when the data directory has no manifest."""
    p = data_dir(root) / "settings.json"
    return json.load(open(p)) if p.exists() else None


def setting_file(model, bench, root=None, pre_hidden=False) -> Path:
    """Parquet file of one Table 2 setting (looked up in settings.json, else the default name).

    pre_hidden=True returns the version of the chains before the hidden-state pass (only for the settings in
    :data:`PRE_HIDDEN`)."""
    root = data_dir(root)
    key = "trajectories_pre_hidden" if pre_hidden else "trajectories"
    if pre_hidden and (model, bench) not in PRE_HIDDEN:
        raise ValueError(f"no pre-hidden-state file for {model}/{bench}")
    man = read_manifest(root)
    if man and key in man:
        for t in man[key]:
            if (t["paper_model_key"], t["paper_bench_key"]) == (model, bench):
                return root / t["file"]
    return root / key / f"{_DEFAULT_FILES[(model, bench)]}.parquet"


def list_settings(root=None, only=""):
    """[(model, bench, parquet path)] for the 16 settings in paper order; ``only`` filters on 'model bench'."""
    return [(m, b, setting_file(m, b, root)) for m, b in SETTINGS if only in f"{m} {b}"]


def _row_to_record(row):
    rec = dict(row)
    rec["steps"] = [s if isinstance(s, dict) else {} for s in (row.get("steps") or [])]
    rec["step_entropies"] = list(row.get("step_entropies") or [])
    rec["features"] = list(row.get("features") or [])
    q = row.get("question_id")
    if q is not None:            # chains without a question keep the scripts' per-chain default group
        rec["question"] = q
    return rec


@lru_cache(maxsize=8)
def _load_cached(path):
    import pyarrow.parquet as pq
    return tuple(_row_to_record(r) for r in pq.read_table(path).to_pylist())


def load_records(path):
    """List of record dicts from one released parquet file, in the original order.

    The step dicts are fresh copies, so callers may modify them.
    """
    return [{**r, "steps": [dict(s) for s in r["steps"]], "step_entropies": list(r["step_entropies"]),
             "features": [dict(f) if isinstance(f, dict) else f for f in r["features"]]}
            for r in _load_cached(str(Path(path).resolve()))]


def load_setting(model, bench, root=None):
    return load_records(setting_file(model, bench, root))


def load_primary(n=2000, root=None):
    """Primary DS-Math-7B-RL / MATH-Hard set: n=2000 (merged, Tables 1 and Figures 2-3) or n=1000."""
    return load_records(data_dir(root) / PRIMARY[n])


def load_actionability_bench(root=None, lite=False):
    name = "actionability_bench_lite" if lite else "actionability_bench"
    return load_records(data_dir(root) / "actionability_bench" / f"{name}.parquet")
