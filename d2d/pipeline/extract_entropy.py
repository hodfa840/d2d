"""Load a model and extract per-token entropy trajectories from CoT generations.

Steps are segmented at sentence ends (. ! ? followed by optional whitespace) or at any
token containing a newline (``segment_steps``); a step's entropy is the mean of its
token entropies.
"""

import re
import json
import math
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def load_model(model_name, load_in_4bit=False, device_map="auto"):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_cfg,
        device_map=device_map,
        torch_dtype=torch.float16 if not load_in_4bit else None,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


class EntropyCapture(torch.nn.Module):
    """
    LogitsProcessor that computes entropy on-the-fly on GPU and discards logits.
    Supports batch_size >= 1. For B>1, stores per-example entropy lists.
    """
    def __init__(self):
        super().__init__()
        self._per_batch: list = []   # List[List[float]] — set on first call
        self._B: int = 0

    def __call__(self, input_ids, scores):
        with torch.no_grad():
            log_p = torch.nn.functional.log_softmax(scores, dim=-1)
            H = -(log_p.exp() * log_p).sum(dim=-1)   # [B]
            B = H.shape[0]
            if self._B == 0:
                self._B = B
                self._per_batch = [[] for _ in range(B)]
            for b in range(B):
                self._per_batch[b].append(H[b].item())
        return scores

    @property
    def entropies(self):
        """For B=1 returns a flat list (backward-compat). For B>1 returns List[List]."""
        if self._B <= 1:
            return self._per_batch[0] if self._per_batch else []
        return self._per_batch

    def batch_entropies(self, b: int):
        """Return entropy list for batch index b."""
        return self._per_batch[b] if b < len(self._per_batch) else []


def generate_with_entropy(model, tokenizer, prompt, max_new_tokens=2048):
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        input_ids = (encoded["input_ids"] if hasattr(encoded, "__getitem__") and not isinstance(encoded, torch.Tensor) else encoded).to(model.device)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    capturer = EntropyCapture()

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=[capturer],   # entropy computed on GPU, no scores stored
        )

    gen_ids = out[0, input_len:]
    tokens = [tokenizer.decode([tid]) for tid in gen_ids.tolist()]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text, tokens, capturer.entropies


def segment_steps(tokens, entropies, boundary="sentence"):
    """Group tokens into reasoning steps; return list of (step_text, mean_entropy)."""
    steps = []
    buf_tokens, buf_ents = [], []

    for tok, ent in zip(tokens, entropies):
        buf_tokens.append(tok)
        buf_ents.append(ent)

        is_boundary = False
        joined = "".join(buf_tokens)
        if boundary == "sentence":
            is_boundary = bool(re.search(r"[.!?]\s*$", joined)) or "\n" in tok
        elif boundary == "newline":
            is_boundary = "\n" in tok

        if is_boundary and buf_ents:
            steps.append({
                "text": joined,
                "mean_entropy": float(np.mean(buf_ents)),
                "token_entropies": buf_ents[:],
            })
            buf_tokens, buf_ents = [], []

    if buf_ents:
        steps.append({
            "text": "".join(buf_tokens),
            "mean_entropy": float(np.mean(buf_ents)),
            "token_entropies": buf_ents[:],
        })

    return steps


def compute_entropy_features(step_entropies, window=5, vocab_size=32000):
    """Given a list of step-level mean entropies, compute the 7-dim feature vector per step."""
    H = np.array(step_entropies, dtype=float)
    S = len(H)
    H_max = math.log(max(vocab_size, 2))

    features = []
    for s in range(S):
        Hs = H[s]
        dHs = H[s] - H[s - 1] if s >= 1 else 0.0
        ddHs = H[s] - 2 * H[s - 1] + H[s - 2] if s >= 2 else 0.0

        win_start = max(0, s - window + 1)
        win = H[win_start: s + 1]
        sigma2 = float(np.var(win))
        win_max = float(np.max(win))
        win_min = float(np.min(win))
        Hs_norm = Hs / H_max

        features.append([Hs, dHs, ddHs, sigma2, win_max, win_min, Hs_norm])

    return features


def process_record(model, tokenizer, record, cfg):
    text, tokens, token_entropies = generate_with_entropy(
        model, tokenizer, record["prompt"],
        max_new_tokens=cfg.get("max_new_tokens", 2048),
    )

    steps = segment_steps(tokens, token_entropies, boundary=cfg.get("step_boundary", "sentence"))
    step_entropies = [s["mean_entropy"] for s in steps]
    features = compute_entropy_features(step_entropies, window=cfg.get("window_size", 5))

    return {
        "id": record["id"],
        "benchmark": record["benchmark"],
        "question": record["question"],
        "gold": record["gold"],
        "generation": text,
        "steps": steps,
        "step_entropies": step_entropies,
        "features": features,
    }


def run_extraction(model, tokenizer, records, cfg, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for i, rec in enumerate(records):
        print(f"[{i+1}/{len(records)}] {rec['id']}")
        result = process_record(model, tokenizer, rec, cfg)
        results.append(result)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    return results
