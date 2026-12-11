"""Load and format benchmark datasets into a unified schema.

Also holds the per-model prompt templates. Every record has
``id, benchmark, question, prompt, messages, gold``.
"""

import re
import json
from pathlib import Path
from datasets import load_dataset

from d2d.paths import data_dir


BENCHMARK_CONFIGS = {
    # openai/openai_humaneval: 164 Python programming problems
    "humaneval": {
        "hf_path": "openai/openai_humaneval",
        "hf_name": None,
        "split": "test",
        "question_field": "prompt",
        "answer_field": None,       # gold is built from test + entry_point
        "answer_extractor": "humaneval_exec",
    },
    # lighteval/MATH-Hard: hard subset (levels 4-5) used in Lightman et al.
    "math500": {
        "hf_path": "lighteval/MATH-Hard",
        "hf_name": None,
        "split": "test",
        "question_field": "problem",
        "answer_field": "solution",
        "answer_extractor": "math_boxed",
    },
    "arc_challenge": {
        "hf_path": "allenai/ai2_arc",
        "hf_name": "ARC-Challenge",
        "split": "test",
        "question_field": "question",
        "answer_field": "answerKey",
        "answer_extractor": "arc_choice",
    },
    # FOLIO is gated on HuggingFace; place the validation split at
    # <D2D_DATA_DIR>/folio_validation.jsonl (not used in the paper)
    "folio": {
        "hf_path": None,
        "local_path": "folio_validation.jsonl",
        "question_field": "conclusion",
        "answer_field": "label",
        "answer_extractor": "folio_label",
    },
    "gsm8k": {
        "hf_path": "openai/gsm8k",
        "hf_name": "main",
        "split": "test",
        "question_field": "question",
        "answer_field": "answer",
        "answer_extractor": "gsm8k_hash",
    },
    # TIGER-Lab/TheoremQA: 800 science/math theorem-application problems
    # We use text-only questions (no picture field) to avoid multimodal complications.
    "theoremqa": {
        "hf_path": "TIGER-Lab/TheoremQA",
        "hf_name": None,
        "split": "test",
        "question_field": "Question",
        "answer_field": "Answer",
        "answer_extractor": "theoremqa_numeric",
    },
    # google-research-datasets/mbpp: 374 Python programming problems (sanitized split)
    "mbpp": {
        "hf_path": "google-research-datasets/mbpp",
        "hf_name": "sanitized",
        "split": "test",
        "question_field": "prompt",
        "answer_field": None,       # gold built from test_list + code
        "answer_extractor": "mbpp_exec",
    },
    # GPQA Diamond: 198 expert-level science MCQ (gated; requires HF token)
    "gpqa_diamond": {
        "hf_path": "Idavidrein/gpqa",
        "hf_name": "gpqa_diamond",
        "split": "train",
        "question_field": None,     # handled specially (shuffle + label choices)
        "answer_field": None,
        "answer_extractor": "arc_choice",
        "hf_token": True,
    },
}

# ── Per-model official prompt templates ───────────────────────────────────────
# Each entry: (system_prompt, user_template)
# system_prompt=None means no system role (use bare chat template or no template).
# user_template uses {question} placeholder.
#
# Models used: DeepSeek-Math-7B-RL, Qwen2.5-7B-Instruct, Qwen3-8B (no-think mode),
# Qwen3-30B-A3B, DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Llama-8B.
# Prompt configs follow each model's published template.

MODEL_PROMPT_CONFIGS = {
    # DeepSeek-Math-7B-RL — model card specifies this exact phrasing
    "deepseek-ai/deepseek-math-7b-rl": {
        "system": None,
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        # The tokenizer's chat template is applied at generation time
        "use_chat_template": True,
    },
    # Qwen2.5-7B-Instruct — model card system prompt + math instruction in user turn
    "Qwen/Qwen2.5-7B-Instruct": {
        "system": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        "use_chat_template": True,
    },
    # Qwen3-8B — thinking disabled (enable_thinking=False) for step-level analysis;
    # the model card math instruction is the same boxed format.
    "Qwen/Qwen3-8B": {
        "system": "You are a helpful and harmless assistant. You are Qwen developed by Alibaba.",
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        "use_chat_template": True,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    # DeepSeek-R1-Distill-Qwen-7B — model card: no system prompt; boxed math directive.
    # Uses DeepSeek chat template (<｜User｜>/<｜Assistant｜>), applied via apply_chat_template.
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": {
        "system": None,
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        "use_chat_template": True,
    },
    # Qwen3-30B-A3B — same template as Qwen3-8B (both are Qwen3 family, no-think mode)
    "Qwen/Qwen3-30B-A3B": {
        "system": "You are a helpful and harmless assistant. You are Qwen developed by Alibaba.",
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        "use_chat_template": True,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    # DeepSeek-R1-Distill-Llama-8B — Llama-3 architecture, DeepSeek R1 distillation.
    # Uses DeepSeek chat template (<｜User｜>/<｜Assistant｜>), not Llama-3 template.
    # system=None is correct; model prepends <think>\n automatically via add_generation_prompt.
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": {
        "system": None,
        "user": (
            "{question}\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}."
        ),
        "use_chat_template": True,
    },
}

# HumanEval prompt: code completion — the model gets function signature+docstring,
# must output the complete implementation (no boxed answer).
_HUMANEVAL_PROMPT_CONFIG = {
    "system": None,
    "user": (
        "Complete the following Python function. "
        "Output the full implementation including the function signature.\n\n"
        "{question}"
    ),
    "use_chat_template": True,
}

# TheoremQA prompt: science/math theorem application — answer can be a number or bool
_THEOREMQA_PROMPT_CONFIG = {
    "system": None,
    "user": (
        "{question}\n\n"
        "Please reason step by step, applying the relevant theorem or formula. "
        "Put your final numerical answer within \\boxed{{}}. "
        "If the answer is True or False, write \\boxed{{True}} or \\boxed{{False}}."
    ),
    "use_chat_template": True,
}

# ARC-Challenge prompt: multiple-choice — ask for a letter answer, not \boxed{}
_ARC_PROMPT_CONFIG = {
    "system": None,
    "user": (
        "{question}\n\n"
        "Please reason step by step. "
        "End your response with: \"The answer is (X).\" "
        "where X is the letter of the correct option (A, B, C, or D)."
    ),
    "use_chat_template": True,
}

# Fallback for unknown models
_DEFAULT_PROMPT_CONFIG = {
    "system": None,
    "user": (
        "{question}\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}."
    ),
    "use_chat_template": True,
}


def get_prompt_config(model_name: str, benchmark: str = "") -> dict:
    """Return the prompt config for a model, falling back to the default."""
    if benchmark == "humaneval":
        cfg = dict(_HUMANEVAL_PROMPT_CONFIG)
        model_cfg = MODEL_PROMPT_CONFIGS.get(model_name, {})
        if model_cfg.get("system"):
            cfg["system"] = model_cfg["system"]
        if model_cfg.get("chat_template_kwargs"):
            cfg["chat_template_kwargs"] = model_cfg["chat_template_kwargs"]
        return cfg
    if benchmark in ("arc_challenge", "gpqa_diamond"):
        cfg = dict(_ARC_PROMPT_CONFIG)
        model_cfg = MODEL_PROMPT_CONFIGS.get(model_name, {})
        if model_cfg.get("system"):
            cfg["system"] = model_cfg["system"]
        if model_cfg.get("chat_template_kwargs"):
            cfg["chat_template_kwargs"] = model_cfg["chat_template_kwargs"]
        return cfg
    if benchmark == "theoremqa":
        cfg = dict(_THEOREMQA_PROMPT_CONFIG)
        model_cfg = MODEL_PROMPT_CONFIGS.get(model_name, {})
        if model_cfg.get("system"):
            cfg["system"] = model_cfg["system"]
        if model_cfg.get("chat_template_kwargs"):
            cfg["chat_template_kwargs"] = model_cfg["chat_template_kwargs"]
        return cfg
    # exact match first, then prefix match
    if model_name in MODEL_PROMPT_CONFIGS:
        return MODEL_PROMPT_CONFIGS[model_name]
    for key in MODEL_PROMPT_CONFIGS:
        if model_name.startswith(key) or key in model_name:
            return MODEL_PROMPT_CONFIGS[key]
    return _DEFAULT_PROMPT_CONFIG


def build_prompt(question: str, model_name: str,
                 benchmark: str = "") -> tuple[str, list[dict]]:
    """
    Return (raw_text_prompt, messages_list) for a question.

    raw_text_prompt: the bare user content (used when no chat template available)
    messages_list: list of {"role": ..., "content": ...} dicts for apply_chat_template
    """
    cfg = get_prompt_config(model_name, benchmark=benchmark)
    user_content = cfg["user"].format(question=question)
    messages = []
    if cfg.get("system"):
        messages.append({"role": "system", "content": cfg["system"]})
    messages.append({"role": "user", "content": user_content})
    return user_content, messages


# ── Answer extractors ─────────────────────────────────────────────────────────

def _extract_boxed(text):
    """Extract content of the last \\boxed{} with proper nested-brace matching."""
    results = []
    i = 0
    while i < len(text):
        idx = text.find(r'\boxed{', i)
        if idx == -1:
            break
        start = idx + len(r'\boxed{')
        depth, j = 1, start
        while j < len(text) and depth > 0:
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[start:j - 1])
        i = idx + 1
    return results[-1].strip() if results else text.strip()


def _extract_gsm8k(text):
    m = re.search(r"####\s*(.+)", text)
    return m.group(1).strip() if m else re.sub(r"[^0-9.\-]", "", text.split()[-1])


def _extract_arc(example):
    """Return the answer letter (A/B/C/D) as gold — always a single letter."""
    return str(example.get("answerKey", "")).strip()


def _arc_format_question(example):
    """Append lettered choices to the ARC question text."""
    question = example.get("question", "")
    choices = example.get("choices", {})
    labels = choices.get("label", [])
    texts  = choices.get("text", [])
    if labels and texts:
        opts = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
        return f"{question}\n\nOptions:\n{opts}"
    return question


def _extract_theoremqa(answer, answer_type):
    """Normalise a TheoremQA gold answer to a canonical string for comparison."""
    a = str(answer).strip()
    t = str(answer_type).strip().lower()
    if t == "bool":
        return "true" if str(a).lower() in ("true", "1", "yes") else "false"
    if t in ("integer", "float"):
        try:
            v = float(a.replace(",", ""))
            return f"{v:.6g}"
        except ValueError:
            return a
    return a.lower()


def _extract_folio(text):
    return str(text).strip().lower()


def _load_folio_local(local_path, n_samples=None, seed=42):
    import random
    path = data_dir() / local_path
    with open(path) as f:
        examples = [json.loads(line) for line in f if line.strip()]
    if n_samples is not None:
        random.seed(seed)
        examples = random.sample(examples, min(n_samples, len(examples)))
    return examples


def _folio_prompt(ex):
    premises = " ".join(ex.get("premises", []))
    conclusion = ex["conclusion"]
    return (
        f"Premises:\n{premises}\n\n"
        f"Conclusion: {conclusion}\n\n"
        "Does the conclusion follow from the premises? Answer True, False, or Unknown."
    )


# ── Public API ────────────────────────────────────────────────────────────────

def load_benchmark(name, n_samples=None, seed=42, model_name=None, split_override=None):
    """
    Load benchmark records.

    Each record contains:
      id, benchmark, question, prompt (raw user text), messages (chat format), gold
    """
    cfg = BENCHMARK_CONFIGS[name]
    if split_override:
        cfg = dict(cfg)
        cfg["split"] = split_override
    _model = model_name or "deepseek-ai/deepseek-math-7b-rl"

    # FOLIO: local file
    if cfg.get("hf_path") is None:
        raw = _load_folio_local(cfg["local_path"], n_samples=n_samples, seed=seed)
        records = []
        for i, ex in enumerate(raw):
            question = ex["conclusion"]
            raw_prompt, messages = build_prompt(question, _model)
            records.append({
                "id": f"folio_{i}",
                "benchmark": "folio",
                "question": question,
                "prompt": raw_prompt,
                "messages": messages,
                "gold": _extract_folio(ex["label"]),
            })
        return records

    kwargs = {"split": cfg["split"]}
    if cfg.get("hf_token"):
        import os
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        kwargs["token"] = token
    if cfg.get("hf_name"):
        ds = load_dataset(cfg["hf_path"], cfg["hf_name"], **kwargs)
    else:
        ds = load_dataset(cfg["hf_path"], **kwargs, trust_remote_code=True)

    # TheoremQA: drop picture-based questions before sampling
    if name == "theoremqa":
        ds = ds.filter(lambda ex: not ex.get("Picture"))

    if n_samples is not None:
        ds = ds.shuffle(seed=seed).select(range(min(n_samples, len(ds))))

    # GPQA Diamond: shuffle choices into A/B/C/D, record correct letter as gold
    if name == "gpqa_diamond":
        import random
        records = []
        for i, ex in enumerate(ds):
            correct = str(ex["Correct Answer"]).strip()
            options = [
                correct,
                str(ex["Incorrect Answer 1"]).strip(),
                str(ex["Incorrect Answer 2"]).strip(),
                str(ex["Incorrect Answer 3"]).strip(),
            ]
            rng = random.Random(seed + i)
            rng.shuffle(options)
            labels = ["A", "B", "C", "D"]
            correct_letter = labels[options.index(correct)]
            opts_text = "\n".join(f"({l}) {t}" for l, t in zip(labels, options))
            question = f"{ex['Question']}\n\nOptions:\n{opts_text}"
            raw_prompt, messages = build_prompt(question, _model, benchmark=name)
            records.append({
                "id": f"gpqa_diamond_{i}",
                "benchmark": "gpqa_diamond",
                "question": question,
                "prompt": raw_prompt,
                "messages": messages,
                "gold": correct_letter,
            })
        return records

    records = []
    for i, ex in enumerate(ds):
        extractor = cfg["answer_extractor"]
        if extractor == "arc_choice":
            question = _arc_format_question(ex)  # includes lettered choices
            gold = _extract_arc(ex)              # returns the letter key
        elif extractor == "humaneval_exec":
            question = ex["prompt"]
            # gold encodes the test harness so score_answer can execute it
            gold = json.dumps({
                "test":        ex["test"],
                "entry_point": ex["entry_point"],
                "task_id":     ex["task_id"],
            })
        elif extractor == "mbpp_exec":
            question = ex["prompt"]
            gold = json.dumps({
                "test_list":   ex["test_list"],
                "task_id":     ex.get("task_id", i),
            })
        elif extractor == "theoremqa_numeric":
            question = ex[cfg["question_field"]]
            gold = _extract_theoremqa(ex[cfg["answer_field"]], ex["Answer_type"])
            # embed answer_type in record so score_answer can apply right tolerance
            ex = dict(ex, _theoremqa_answer_type=ex["Answer_type"])
        else:
            question = ex[cfg["question_field"]]
            raw_answer = ex[cfg["answer_field"]]
            if extractor == "math_boxed":
                gold = _extract_boxed(str(raw_answer))
            elif extractor == "gsm8k_hash":
                gold = _extract_gsm8k(str(raw_answer))
            elif extractor == "folio_label":
                gold = _extract_folio(raw_answer)
            else:
                gold = str(raw_answer).strip()

        raw_prompt, messages = build_prompt(question, _model, benchmark=name)

        records.append({
            "id": f"{name}_{i}",
            "benchmark": name,
            "question": question,
            "prompt": raw_prompt,
            "messages": messages,
            "gold": gold,
        })

    return records
