"""D2D-Causal: a two-layer causal transformer over the step features x_1..x_s.

Architecture: linear input projection + LayerNorm, 2 pre-norm TransformerEncoder layers
(d_model 32, 4 heads, feed-forward 128, dropout 0.2) with a causal mask, and a linear head that outputs
the logit of P(correct) at every step. Training: per-step BCE with positive-class weight n_wrong/n_correct,
AdamW (lr 1e-3, weight decay 1e-3), cosine schedule, 60 epochs, batch 32 chains, gradient clipping 1.0.
The abort score of a step is 1 - P(correct).

Two training/evaluation paths, kept as they were run:
* :func:`run_causal_cv_main`  -- main protocol (Table 2): 11 features, 5-fold StratifiedKFold (seed 42),
  tau tuned on each validation fold. Uses the global torch / numpy RNGs, which the caller seeds once.
* :func:`nested_fit_predict` -- nested protocol (Supplement R): 10 features (no s/T), seeded per fit.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from .features import causal_rows_main, causal_rows_nested, v20_of
from .metrics import best_abort_advantage
from .protocol_main import aa_tcaa_at_thr, TAU_GRID_MAIN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CausalD2D(nn.Module):
    def __init__(self, in_dim=11, d_model=32, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                                               dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):
        T = x.shape[1]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        h = self.transformer(self.input_proj(x), mask=causal_mask, src_key_padding_mask=key_padding_mask)
        return self.classifier(h).squeeze(-1)


def _pad(tensors, in_dim, device):
    T = max(t.shape[0] for t in tensors)
    padded = torch.zeros(len(tensors), T, in_dim, device=device)
    mask = torch.ones(len(tensors), T, dtype=torch.bool, device=device)
    for i, t in enumerate(tensors):
        padded[i, :t.shape[0]] = t.to(device); mask[i, :t.shape[0]] = False
    return padded, mask


# ── main protocol (Table 2) ──────────────────────────────────────────────────
def build_chain_tensors(records, v20):
    chains = []
    for cid, rec in enumerate(records):
        rows = causal_rows_main(rec, v20)
        if rows:
            chains.append((torch.tensor(rows, dtype=torch.float32), int(rec.get("correct", False)), cid))
    return chains


def train_main(model, train_chains, epochs=60, lr=1e-3, batch_size=32):
    device = next(model.parameters()).device
    all_y = [y for _, y, _ in train_chains]
    n_pos = max(sum(all_y), 1); n_neg = max(len(all_y) - n_pos, 1)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        idx = np.random.permutation(len(train_chains))
        for start in range(0, len(train_chains), batch_size):
            batch = [train_chains[i] for i in idx[start:start + batch_size]]
            tensors, labels, _ = zip(*batch)
            padded, pmask = _pad(tensors, tensors[0].shape[1], device)
            lbls = torch.tensor(labels, dtype=torch.float32, device=device)
            logits = model(padded, key_padding_mask=pmask)
            valid = ~pmask
            loss = crit(logits[valid], lbls.unsqueeze(1).expand_as(logits)[valid])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


def predict_main(model, chains):
    device = next(model.parameters()).device
    model.eval()
    out = {}
    with torch.no_grad():
        for tensor, _, cid in chains:
            probs = torch.sigmoid(model(tensor.unsqueeze(0).to(device))[0]).cpu().numpy()
            out[cid] = (1.0 - probs).tolist()
    return out


def run_causal_cv_main(records, n_splits=5, seed=42, epochs=60, verbose=True):
    """D2D-Causal under the main protocol. Returns (mean TCAA, mean AA, SD of TCAA over folds, folds)."""
    chains = build_chain_tensors(records, v20_of(records))
    chain_y = np.array([y for _, y, _ in chains])
    slens = {i: max(len(r.get("steps", [])), 1) for i, r in enumerate(records)}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(np.arange(len(chains)), chain_y)):
        model = train_main(CausalD2D(in_dim=11).to(DEVICE), [chains[i] for i in tr_idx], epochs=epochs)
        va = [chains[i] for i in va_idx]
        sb = predict_main(model, va)
        va_cids = [c[2] for c in va]
        va_records = [records[c] for c in va_cids]
        va_sb = {new: sb[old] for new, old in enumerate(va_cids)}
        va_st = {new: list(range(len(sb[old]))) for new, old in enumerate(va_cids)}
        va_len = {new: slens[old] for new, old in enumerate(va_cids)}
        best = (-1.0, 0.5, 0.0, 0.0, 0.0)
        for t in TAU_GRID_MAIN:
            aa_t, tcaa_t, tpr_t, fpr_t = aa_tcaa_at_thr(va_records, va_sb, va_st, va_len, t)
            if aa_t > best[0]:
                best = (aa_t, t, tcaa_t, tpr_t, fpr_t)
        folds.append({"aa": best[0], "tcaa": best[2], "thr": float(best[1]), "tpr": best[3], "fpr": best[4]})
        if verbose:
            print(f"    causal fold {k + 1}/{n_splits}: AA={best[0] * 100:.1f} TCAA={best[2] * 100:.1f} "
                  f"tau={best[1]:.2f}", flush=True)
    return (float(np.mean([f["tcaa"] for f in folds])), float(np.mean([f["aa"] for f in folds])),
            float(np.std([f["tcaa"] for f in folds], ddof=1)), folds)


# ── standardized-input variant (Figure 3A, ActionabilityBench) ────────────────
def run_causal_cv_standardized(records, grouped=True, seed=42, epochs=60, lr=1e-3):
    """D2D-Causal with inputs standardized on the training chains of each fold and tau tuned on the scored
    fold over arange(0.3, 0.95, 0.05).

    grouped=True: StratifiedGroupKFold(5) by question (Figure 3A); grouped=False: StratifiedKFold(5, shuffle,
    seed) (ActionabilityBench). Uses the global torch / numpy RNGs. Returns per-fold (AA, TPR, FPR).
    """
    v20 = v20_of(records)
    chains = []
    for cid, rec in enumerate(records):
        n = min(len(rec.get("steps", [])), len(rec.get("step_entropies", [])))
        rows = causal_rows_main(rec, v20)[:n]
        if rows:
            chains.append((torch.tensor(rows, dtype=torch.float32), int(rec.get("correct", False)), cid))
    if len(chains) < 10:
        return []
    lab = np.array([y for _, y, _ in chains])
    if grouped:
        qid = {}
        groups = np.array([qid.setdefault(records[c].get("question", str(c)), len(qid)) for _, _, c in chains])
        splits = StratifiedGroupKFold(n_splits=5).split(range(len(chains)), lab, groups=groups)
    else:
        splits = StratifiedKFold(n_splits=min(5, len(chains) // 4), shuffle=True,
                                 random_state=seed).split(range(len(chains)), lab)
    folds = []
    for tr_i, te_i in splits:
        tr = [chains[i] for i in tr_i]; te = [chains[i] for i in te_i]
        allx = torch.cat([c[0] for c in tr], dim=0)
        mu, sd = allx.mean(0), allx.std(0).clamp(min=1e-6)
        norm = lambda lst: [((t - mu) / sd, y, c) for t, y, c in lst]
        model = train_main(CausalD2D(in_dim=11).to(DEVICE), norm(tr), epochs=epochs, lr=lr)
        folds.append(best_abort_advantage(predict_main(model, norm(te)), {c: y for _, y, c in te}))
    return folds


# ── nested protocol (Supplement R) ───────────────────────────────────────────
class NestedCausalSetting:
    """Same chain filter (> MIN_STEP steps) and question groups as protocol_nested.Setting."""

    def __init__(self, records, min_step=2):
        n_steps = [min(len(r.get("steps", [])), len(r.get("step_entropies", []))) for r in records]
        keep = [i for i, n in enumerate(n_steps) if n > min_step]
        self.recs = [records[i] for i in keep]
        self.y = np.array([int(bool(r.get("correct"))) for r in self.recs])
        qid = {}
        self.g = np.array([qid.setdefault(r.get("question", str(i)), len(qid)) for i, r in zip(keep, self.recs)])


def nested_fit_predict(S, tr, te, seed, epochs=60, lr=1e-3, batch=32, dropout=0.2, device=DEVICE):
    """Train on chains tr (v20 and scaling from tr only); return {chain: per-step abort score} for te."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    v20 = v20_of([S.recs[c] for c in tr])
    feats = {c: causal_rows_nested(S.recs[c], v20) for c in list(tr) + list(te)}
    allx = np.vstack([feats[c] for c in tr])
    mu, sd = allx.mean(0), np.maximum(allx.std(0), 1e-6)
    Xtr = [(feats[c] - mu) / sd for c in tr]; ytr = S.y[tr]
    in_dim = allx.shape[1]
    model = CausalD2D(in_dim=in_dim, dropout=dropout).to(device)
    n_pos = max(int(ytr.sum()), 1); n_neg = max(len(ytr) - n_pos, 1)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        idx = rng.permutation(len(Xtr))
        for b in range(0, len(idx), batch):
            sel = idx[b:b + batch]
            pad, mask = _pad([torch.from_numpy(Xtr[i]) for i in sel], in_dim, device)
            yb = torch.tensor(ytr[sel], dtype=torch.float32, device=device)
            logits = model(pad, key_padding_mask=mask)
            valid = ~mask
            loss = crit(logits[valid], yb.unsqueeze(1).expand_as(logits)[valid])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    model.eval(); out = {}
    with torch.no_grad():
        for c in te:
            x = torch.from_numpy((feats[c] - mu) / sd).unsqueeze(0).to(device)
            out[c] = 1.0 - torch.sigmoid(model(x)[0]).cpu().numpy()
    return out
