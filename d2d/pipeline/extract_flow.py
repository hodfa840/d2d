"""
LaminarCapture: per-token hidden-state flow feature extraction.

Computes three flow features on-GPU per generated token:
  v_t  — layer velocity (mean speed across K sampled layers)
  c_t  — layer coherence (pairwise cosine agreement on velocity direction)
  e_t  — kinematic inconsistency (L2 norm of hidden-state acceleration, 1-step lag)
Step-level v_s, c_s, e_s are the means over the step's tokens (aggregate_step_flow).

Memory: O(K * d) rolling buffer — raw hidden states are discarded immediately.
Design mirrors EntropyCapture in extract_entropy.py.
"""

import re
import json
import torch
import numpy as np
from pathlib import Path

from d2d.pipeline.extract_entropy import (
    load_model,
    EntropyCapture,
    segment_steps,
    compute_entropy_features,
)


# ── Layer index selection ─────────────────────────────────────────────────────

def get_layer_indices(model, k=4):
    """
    Select K layer indices spanning the full network depth.

    Strategy: [L//8, L//4, L//2, 7L//8] for k=4.
    Rationale: maximises the shallow/deep contrast for layer coherence c_t.
    Layer shear requires comparing early syntactic layers against late
    semantic/answer-formation layers. Pure even spacing
    (step = L//(k+1)) clusters indices in the middle zone and misses both
    ends of the network.

    For k != 4, places indices at quantiles [1/(k+1), ..., k/(k+1)] of
    [L//8, 7L//8] so coverage always includes early and late zones.
    """
    try:
        n_layers = len(model.model.layers)
    except AttributeError:
        raise RuntimeError("model.model.layers not found — unsupported architecture")

    if k == 4:
        # Fixed anchors: early / mid-early / mid-late / late
        indices = [
            max(1,      n_layers // 8),        # ~12% — past embedding zone
            max(2,      n_layers // 4),        # ~25% — early reasoning
                        n_layers // 2,         # ~50% — core representations
            min(n_layers - 2, 7 * n_layers // 8),  # ~87% — answer formation
        ]
    else:
        # General: spread evenly between L//8 and 7L//8
        lo  = max(1, n_layers // 8)
        hi  = min(n_layers - 2, 7 * n_layers // 8)
        step = (hi - lo) // (k - 1) if k > 1 else 0
        indices = [lo + step * i for i in range(k)]

    return indices


# ── LaminarCapture hook ──────────────────────────────────────────────────────────

class LaminarCapture:
    """
    Forward hooks on K transformer layers.
    Computes v_t, c_t, e_t on-GPU per token; discards raw hidden states.

    Usage:
        cap = LaminarCapture(layer_indices)
        cap.register(model)
        ... model.generate(...) ...
        cap.remove()
        features = cap.token_features  # list of {"v", "c", "e"} per generated token
    """

    def __init__(self, layer_indices):
        self.layer_indices = list(layer_indices)
        self.K = len(self.layer_indices)
        self._hooks = []
        self._B = None  # detected on first hook call

        # Rolling buffers: init as None; resized when B is known
        self.h_prev  = {i: None for i in self.layer_indices}
        self.h_pprev = {i: None for i in self.layer_indices}

        # Per-token collector (reset after each token's K hooks have fired)
        self._h_curr_batch = {}
        self._fired_count = 0

        # Output: List[List[Dict]] — token_features[b][t] for B>1
        #         List[Dict]       — token_features[t]    for B=1 (via property)
        self.token_features = [[]]  # will be resized to [B][] on first hook

    # ── Hook callback ─────────────────────────────────────────────────────────

    def _on_layer(self, layer_idx, module, inp, output):
        try:
            raw = output[0] if isinstance(output, (tuple, list)) else output
            h = raw.detach()                        # [B, seq_len, d]
            B = h.shape[0]
            h_curr = h[:, -1, :].clone()            # [B, d] — all batch items
            is_prefill = (h.shape[1] > 1)
        except Exception:
            self._fired_count += 1
            if self._fired_count == self.K:
                self._fired_count = 0
                self._h_curr_batch = {}
            return

        # Initialise per-batch buffers on first decode token
        if self._B is None:
            self._B = B
            self.h_prev  = {i: None for i in self.layer_indices}
            self.h_pprev = {i: None for i in self.layer_indices}
            self.token_features = [[] for _ in range(B)]

        self._h_curr_batch[layer_idx] = (h_curr, is_prefill)
        self._fired_count += 1

        if self._fired_count == self.K:
            self._process_batch()
            self._fired_count = 0
            self._h_curr_batch = {}

    def _process_batch(self):
        if len(self._h_curr_batch) < self.K:
            return

        is_prefill = any(pf for (_, pf) in self._h_curr_batch.values())
        B = self._B or 1

        if is_prefill:
            for ell, (h_c, _) in self._h_curr_batch.items():
                self.h_prev[ell] = h_c   # [B, d]
            return

        # ── Decode step (vectorised over batch) ──────────────────────────────

        for b in range(B):
            velocities = {}
            speed_vals = []

            for ell in self.layer_indices:
                entry = self._h_curr_batch.get(ell)
                if entry is None or self.h_prev[ell] is None:
                    continue
                h_curr_b = entry[0][b]              # [d]
                h_prev_b = self.h_prev[ell][b]      # [d]
                v_ell = h_curr_b - h_prev_b
                velocities[ell] = v_ell
                speed_vals.append(v_ell.norm().item())

            v_t = float(np.mean(speed_vals)) if speed_vals else None

            c_t = None
            v_vecs = list(velocities.values())
            if len(v_vecs) >= 2:
                cosines = []
                for i in range(len(v_vecs)):
                    for j in range(i + 1, len(v_vecs)):
                        cos_val = torch.nn.functional.cosine_similarity(
                            v_vecs[i].unsqueeze(0), v_vecs[j].unsqueeze(0)
                        ).item()
                        cosines.append(cos_val)
                c_t = float(np.mean(cosines)) if cosines else None

            e_t = None
            e_vals = []
            for ell in self.layer_indices:
                entry = self._h_curr_batch.get(ell)
                if entry is None or self.h_prev[ell] is None or self.h_pprev[ell] is None:
                    continue
                h_curr_b  = entry[0][b]
                h_prev_b  = self.h_prev[ell][b]
                h_pprev_b = self.h_pprev[ell][b]
                acc = h_curr_b - 2.0 * h_prev_b + h_pprev_b
                e_vals.append(acc.norm().item())
            if e_vals:
                e_t = float(np.mean(e_vals))

            self.token_features[b].append({"v": v_t, "c": c_t, "e": e_t})

        # Update rolling buffers ([B, d] tensors)
        for ell in self.layer_indices:
            entry = self._h_curr_batch.get(ell)
            if entry is not None:
                self.h_pprev[ell] = self.h_prev[ell]
                self.h_prev[ell]  = entry[0]        # [B, d]

    # ── Registration / cleanup ────────────────────────────────────────────────

    def register(self, model):
        for idx in self.layer_indices:
            layer = model.model.layers[idx]
            handle = layer.register_forward_hook(
                lambda mod, inp, out, i=idx: self._on_layer(i, mod, inp, out)
            )
            self._hooks.append(handle)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def reset(self):
        self._B = None
        self.h_prev  = {i: None for i in self.layer_indices}
        self.h_pprev = {i: None for i in self.layer_indices}
        self._h_curr_batch = {}
        self._fired_count = 0
        self.token_features = [[]]


# ── Generation ────────────────────────────────────────────────────────────────

def _encode_prompt(tokenizer, prompt, messages=None, chat_template_kwargs=None):
    """
    Return input_ids tensor [1, L].

    If `messages` is given (list of {"role", "content"} dicts) it is used directly
    with apply_chat_template — this carries system prompts and model-specific
    formatting.  Otherwise falls back to the legacy single-user-turn path.
    chat_template_kwargs (dict) is forwarded to apply_chat_template (e.g.
    enable_thinking=False for Qwen3).
    """
    kwargs = dict(chat_template_kwargs or {})
    if messages is not None and getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", **kwargs
        )
    elif getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", **kwargs
        )
    else:
        return tokenizer(prompt, return_tensors="pt")["input_ids"]
    ids = (encoded["input_ids"]
           if hasattr(encoded, "__getitem__") and not isinstance(encoded, torch.Tensor)
           else encoded)
    return ids  # [1, L]


def generate_batch_with_flow(model, tokenizer, prompts, layer_indices=None,
                              max_new_tokens=8192, do_sample=False,
                              temperature=1.0, top_p=1.0,
                              messages_list=None, chat_template_kwargs=None):
    """
    Generate for a batch of prompts simultaneously.
    Returns List of (text, tokens, token_entropies, token_flow_features) — one per prompt.
    Uses left-padding so all examples run in one model.generate call.

    messages_list: optional List[List[dict]] — if given, each entry is the full
        messages (system + user) for the corresponding prompt, used for
        apply_chat_template so model-specific system prompts are honoured.
    chat_template_kwargs: dict forwarded to apply_chat_template (e.g. enable_thinking=False).
    """
    if layer_indices is None:
        layer_indices = get_layer_indices(model)

    pad_id = tokenizer.eos_token_id or 0
    all_ids = [
        _encode_prompt(tokenizer, p,
                       messages=messages_list[i] if messages_list else None,
                       chat_template_kwargs=chat_template_kwargs)[0]
        for i, p in enumerate(prompts)
    ]   # list of [Li]
    max_len  = max(ids.shape[0] for ids in all_ids)

    # Left-pad to max_len
    padded, masks = [], []
    for ids in all_ids:
        pad_len = max_len - ids.shape[0]
        padded.append(torch.cat([ids.new_full((pad_len,), pad_id), ids]))
        masks.append(torch.cat([ids.new_zeros(pad_len), ids.new_ones(ids.shape[0])]))

    input_ids      = torch.stack(padded).to(model.device)   # [B, max_len]
    attention_mask = torch.stack(masks).to(model.device)

    entropy_cap = EntropyCapture()
    flow_cap    = LaminarCapture(layer_indices)
    flow_cap.register(model)

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        logits_processor=[entropy_cap],
        pad_token_id=pad_id,
    )
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)

    try:
        with torch.no_grad():
            out = model.generate(**gen_kwargs)   # [B, max_len + gen_len]
    finally:
        flow_cap.remove()

    eos_id = tokenizer.eos_token_id
    results = []
    for b in range(len(prompts)):
        gen_ids = out[b, max_len:]                           # generated tokens only
        # Trim at first EOS (pads after EOS are artefacts of batch generation)
        id_list = gen_ids.tolist()
        if eos_id is not None and eos_id in id_list:
            cut = id_list.index(eos_id)
            gen_ids = gen_ids[:cut]

        tokens = [tokenizer.decode([tid]) for tid in gen_ids.tolist()]
        text   = tokenizer.decode(gen_ids, skip_special_tokens=True)
        ents   = entropy_cap.batch_entropies(b)[:len(tokens)]
        feats  = flow_cap.token_features[b][:len(tokens)] if b < len(flow_cap.token_features) else []
        results.append((text, tokens, ents, feats))

    return results


def generate_with_flow(model, tokenizer, prompt, layer_indices=None, max_new_tokens=8192):
    """Single-prompt wrapper around generate_batch_with_flow (backward compat)."""
    return generate_batch_with_flow(
        model, tokenizer, [prompt],
        layer_indices=layer_indices, max_new_tokens=max_new_tokens,
    )[0]


# ── Step-level aggregation ────────────────────────────────────────────────────

def aggregate_step_flow(tokens, token_flow_features, boundary="sentence"):
    """Aggregate token-level flow features to reasoning-step level."""
    steps = []
    buf_tokens = []
    buf_v, buf_c, buf_e = [], [], []

    for tok, feat in zip(tokens, token_flow_features):
        buf_tokens.append(tok)
        if feat.get("v") is not None:
            buf_v.append(feat["v"])
        if feat.get("c") is not None:
            buf_c.append(feat["c"])
        if feat.get("e") is not None:
            buf_e.append(feat["e"])

        is_boundary = False
        joined = "".join(buf_tokens)
        if boundary == "sentence":
            is_boundary = bool(re.search(r"[.!?]\s*$", joined)) or "\n" in tok
        elif boundary == "newline":
            is_boundary = "\n" in tok

        if is_boundary:
            steps.append({
                "text": joined,
                "v_s": float(np.mean(buf_v)) if buf_v else None,
                "c_s": float(np.mean(buf_c)) if buf_c else None,
                "e_s": float(np.mean(buf_e)) if buf_e else None,
            })
            buf_tokens = []
            buf_v, buf_c, buf_e = [], [], []

    if buf_tokens:
        steps.append({
            "text": "".join(buf_tokens),
            "v_s": float(np.mean(buf_v)) if buf_v else None,
            "c_s": float(np.mean(buf_c)) if buf_c else None,
            "e_s": float(np.mean(buf_e)) if buf_e else None,
        })

    return steps


# ── Record processing ─────────────────────────────────────────────────────────

def process_record_flow(model, tokenizer, record, cfg, layer_indices=None):
    """
    Generate + extract entropy and flow features for one record.
    Output schema is the entropy-only record schema plus v_s, c_s, e_s per step.

    Respects record["messages"] (full system+user chat messages) and
    cfg["chat_template_kwargs"] (e.g. {"enable_thinking": False} for Qwen3) so
    that model-specific prompt formatting is applied correctly.
    """
    if layer_indices is None:
        layer_indices = get_layer_indices(model, k=cfg.get("flow_k", 4))

    messages          = record.get("messages")          # List[dict] or None
    ct_kwargs         = cfg.get("chat_template_kwargs") # dict or None

    results = generate_batch_with_flow(
        model, tokenizer,
        prompts=[record["prompt"]],
        layer_indices=layer_indices,
        max_new_tokens=cfg.get("max_new_tokens", 2048),
        messages_list=[messages] if messages else None,
        chat_template_kwargs=ct_kwargs,
    )
    text, tokens, token_entropies, token_flow = results[0]

    boundary = cfg.get("step_boundary", "sentence")

    ent_steps = segment_steps(tokens, token_entropies, boundary=boundary)
    step_entropies = [s["mean_entropy"] for s in ent_steps]
    entropy_features = compute_entropy_features(step_entropies, window=cfg.get("window_size", 5))

    flow_steps = aggregate_step_flow(tokens, token_flow, boundary=boundary)

    n_steps = min(len(ent_steps), len(flow_steps))
    combined_steps = []
    for i in range(n_steps):
        combined_steps.append({
            **ent_steps[i],
            "v_s": flow_steps[i]["v_s"],
            "c_s": flow_steps[i]["c_s"],
            "e_s": flow_steps[i]["e_s"],
        })

    combined_features = []
    for i in range(n_steps):
        ef = entropy_features[i] if i < len(entropy_features) else [None] * 7
        combined_features.append({
            "H_s":     ef[0],
            "dH_s":    ef[1],
            "sigma2_s": ef[3],   # windowed variance — used in entropy ablation
            "v_s":  flow_steps[i]["v_s"] if i < len(flow_steps) else None,
            "c_s":  flow_steps[i]["c_s"] if i < len(flow_steps) else None,
            "e_s":  flow_steps[i]["e_s"] if i < len(flow_steps) else None,
        })

    return {
        "id":           record["id"],
        "benchmark":    record["benchmark"],
        "question":     record["question"],
        "gold":         record["gold"],
        "generation":   text,
        "steps":        combined_steps,
        "step_entropies": step_entropies,
        "features":     combined_features,
        "layer_indices": layer_indices,
    }


def _extract_flow_for_tokens(gen_hidden, layer_indices, n_tokens):
    """
    Compute per-token flow features (v, c, e) from pre-computed hidden states.

    Used by the vLLM two-pass pipeline (scripts/pipeline/add_flow_features.py):
    vLLM generates tokens, then a single HF forward pass recovers hidden states,
    and this function computes the same
    features that LaminarCapture would have captured during generation.

    Args:
        gen_hidden: list of tensors (one per ALL model layers), each [T_gen, d],
                    already sliced to the generation portion (prompt stripped).
        layer_indices: list of K layer indices to select from gen_hidden.
        n_tokens: number of generation tokens (== gen_hidden[0].shape[0]).

    Returns:
        List[Dict] with keys 'v', 'c', 'e' for each of n_tokens tokens.
    """
    if n_tokens == 0:
        return []

    # Select K layers: shape [K, T, d]
    selected = torch.stack([gen_hidden[i].float() for i in layer_indices], dim=0)
    K, T, d = selected.shape

    features = [{"v": 0.0, "c": 1.0, "e": 0.0}]  # t=0 has no predecessor

    if T < 2:
        return features

    # Velocity vectors: [K, T-1, d] differences between consecutive tokens
    vel = selected[:, 1:, :] - selected[:, :-1, :]          # [K, T-1, d]
    v_norms = vel.norm(dim=-1)                                # [K, T-1]
    v_mean = v_norms.mean(dim=0).tolist()                    # [T-1]

    # Coherence: mean pairwise cosine similarity of velocity vectors across layers
    if K >= 2:
        vel_norm = vel / (v_norms.unsqueeze(-1) + 1e-8)     # [K, T-1, d] unit vecs
        # [T-1] mean of all K*(K-1)/2 pairwise cosines
        cossims = []
        for a in range(K):
            for b in range(a + 1, K):
                cos = (vel_norm[a] * vel_norm[b]).sum(-1)    # [T-1]
                cossims.append(cos)
        c_mean = torch.stack(cossims, dim=0).mean(dim=0).tolist()  # [T-1]
    else:
        c_mean = [1.0] * (T - 1)

    # Acceleration: mean per-layer L2 norm of hidden-state second difference
    # Matches LaminarCapture: e_t = mean_layers ||h_t - 2*h_{t-1} + h_{t-2}||
    acc = selected[:, 2:, :] - 2.0 * selected[:, 1:-1, :] + selected[:, :-2, :]  # [K, T-2, d]
    e_norms = acc.norm(dim=-1).mean(dim=0).tolist()   # [T-2]
    e_vals = [0.0, 0.0] + e_norms                     # t=0,1 have no second difference

    for t in range(T - 1):
        features.append({
            "v": float(v_mean[t]),
            "c": float(c_mean[t]),
            "e": float(e_vals[t]),
        })

    return features


def run_flow_extraction(model, tokenizer, records, cfg, output_path, layer_indices=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if layer_indices is None:
        layer_indices = get_layer_indices(model, k=cfg.get("flow_k", 4))
    print(f"LaminarCapture layer indices: {layer_indices}")

    results = []
    for i, rec in enumerate(records):
        print(f"[{i+1}/{len(records)}] {rec['id']}")
        result = process_record_flow(model, tokenizer, rec, cfg, layer_indices=layer_indices)
        results.append(result)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    return results
