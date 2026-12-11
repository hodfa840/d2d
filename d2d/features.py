"""Per-step feature builders.

Every step s of a chain gets a feature vector built from the released per-step signals:

    v_s      hidden-state velocity              c_s   cross-layer coherence
    e_s      kinematic inconsistency            H_s   step entropy (``step_entropies``)
    s        step index (0-based)               s/T   relative position
    dH_s     entropy change H_s - H_{s-1}       sigma2_H  entropy variance over the last 5 steps

Three builders exist because the paper's tables were produced by three code paths; each is kept
exactly as it was run so that the numbers reproduce:

* :func:`step_matrix` -- 11 columns (the 8 features above plus dv_s, v_run, H_run) for the main
  protocol (Table 2, Table 1 build-up, Figure 3B). Column indices are in :data:`COLS11`.
* :func:`chain_features` -- 8 columns per chain for the nested protocol (Supplement R).
* :func:`causal_rows_main` / :func:`causal_rows_nested` -- per-chain sequences for D2D-Causal.

Missing signals (``None``) are imputed as 0, as in the original runs.
"""
import math

import numpy as np

# ── 11-column step matrix (main protocol) ────────────────────────────────────
COLS11 = ["v_s", "c_s", "e_s", "H_s", "s", "s/T", "dv_s", "dH_s", "v_run", "H_run", "sigma2_H"]
F11_ALL = list(range(11))                # D2D-LogReg in Table 2 (main protocol)
F11_INV = [0, 1, 2, 3, 6, 7, 8, 9, 10]   # D2D-Inv in Table 2: no s, no s/T
F11_POSITION = [4, 5]                    # Table 1 "Position only"
F11_ENTROPY_POS = [3, 4, 5, 7, 10]       # Table 1 "+ Entropy"
F11_D2D8 = [0, 1, 2, 3, 4, 5, 7, 10]     # Table 1 "Full D2D (8 features)", Figure 3B


def _v20(records):
    v_global = [s["v_s"] for r in records for s in r.get("steps", []) if s.get("v_s") is not None]
    return float(np.percentile(v_global, 20)) if v_global else 0.0


def step_matrix(records):
    """Flat step-level matrix over all chains.

    Returns ``X`` (n_steps x 11, float32), ``y`` (chain label of each step, 1 = correct),
    ``chain_ids``, ``step_idx`` and ``chain_len`` (number of steps T of the step's chain).
    Steps with neither v_s nor an entropy are skipped; s/T uses the realized chain length T.
    """
    rows, labels, cids, step_indices, chain_lengths = [], [], [], [], []
    v20 = _v20(records)
    for ci, rec in enumerate(records):
        steps = rec.get("steps", [])
        Hs = rec.get("step_entropies", [])
        T = len(steps)
        if T == 0:
            continue
        y = int(rec.get("correct", False))
        prev_v, prev_H = None, None
        v_run, H_run = 0, 0
        for i, s_i in enumerate(steps):
            vs, cs, es = s_i.get("v_s"), s_i.get("c_s"), s_i.get("e_s")
            Hs_i = Hs[i] if i < len(Hs) else None
            if vs is None and Hs_i is None:
                continue
            vs = vs if vs is not None else 0.0
            cs = cs if cs is not None else 0.0
            es = es if es is not None else 0.0
            Hs_i = Hs_i if Hs_i is not None else 0.0
            v_delta = (vs - prev_v) if prev_v is not None else 0.0
            H_delta = (Hs_i - prev_H) if prev_H is not None else 0.0
            v_run = v_run + 1 if vs < v20 else 0
            H_run = H_run + 1 if Hs_i < 0.05 else 0
            win_H = [Hs[j] for j in range(max(0, i - 4), i + 1) if j < len(Hs)]
            sigma_H = float(np.var(win_H)) if len(win_H) >= 2 else 0.0
            rows.append([vs, cs, es, Hs_i, float(i), i / max(T - 1, 1),
                         v_delta, H_delta, float(v_run), float(H_run), sigma_H])
            labels.append(y)
            cids.append(ci)
            step_indices.append(i)
            chain_lengths.append(T)
            prev_v, prev_H = vs, Hs_i
    X = np.array(rows, dtype=np.float32)
    np.nan_to_num(X, copy=False, nan=0.0)
    return X, np.array(labels), np.array(cids), np.array(step_indices), np.array(chain_lengths)


def probe_matrix11(records):
    """11 columns (as :data:`COLS11`) per step, n_steps = min(len(steps), len(step_entropies)); missing v_s is
    imputed as 0 without breaking the dv / v_run features. Used by Table 1's D2D-Inv row and ActionabilityBench.
    Returns X (float32), y (chain label per step), chain ids."""
    rows, labels, cids = [], [], []
    v_glob = [s["v_s"] for r in records for s in r.get("steps", []) if s.get("v_s") is not None]
    v20 = np.percentile(v_glob, 20) if v_glob else 0.0
    for ci, rec in enumerate(records):
        steps, Hs = rec.get("steps", []), rec.get("step_entropies", [])
        n = min(len(steps), len(Hs)); y = int(rec.get("correct", False))
        prev_v = prev_H = None; v_run = H_run = 0
        for i in range(n):
            s = steps[i]; vs_raw = s.get("v_s"); cs = s.get("c_s"); es = s.get("e_s"); H = Hs[i]
            vs = vs_raw if vs_raw is not None else 0.0
            v_delta = (vs - prev_v) if (prev_v is not None and vs_raw is not None) else 0.0
            H_delta = (H - prev_H) if (prev_H is not None and H is not None) else 0.0
            v_run = v_run + 1 if (vs_raw is not None and vs < v20) else 0
            H_run = H_run + 1 if (H is not None and H < 0.05) else 0
            win = [Hs[j] for j in range(max(0, i - 4), i + 1) if Hs[j] is not None]
            rows.append([vs, cs if cs is not None else 0.0, es if es is not None else 0.0,
                         H if H is not None else 0.0, float(i), i / max(n - 1, 1), v_delta, H_delta,
                         float(v_run), float(H_run), float(np.var(win)) if len(win) >= 2 else 0.0])
            labels.append(y); cids.append(ci)
            prev_v = vs if vs_raw is not None else prev_v
            prev_H = H
    X = np.array(rows, dtype=np.float32); np.nan_to_num(X, copy=False, nan=0.0)
    return X, np.array(labels, dtype=np.int32), np.array(cids, dtype=np.int32)


# ── 8-column per-chain features (nested protocol) ────────────────────────────
COLS8 = ["v_s", "c_s", "e_s", "H_s", "s", "s/T", "dH_s", "sigma2_H"]
# Feature sets of the nested protocol (Supplement R). None of them uses the realized length T
# except "main", which keeps s/T as in the main tables.
NESTED_COLS = {
    "main": [0, 1, 2, 3, 4, 5, 6, 7],   # 8 features incl. s/T with true T (main-table feature set)
    "d2d": [0, 1, 2, 3, 4, 6, 7],       # D2D-LogReg: v, c, e, H, s, dH, sigma2_H
    "inv": [0, 1, 2, 3, 6, 7],          # D2D-Inv: no s, no s/T (+ length-decile weights)
    "pce": [3, 4],                      # position-calibrated entropy: H_s and s
}


def chain_features(rec):
    """(n_steps x 8) features of one chain, n_steps = min(len(steps), len(step_entropies))."""
    steps, Hs = rec.get("steps", []), rec.get("step_entropies", [])
    n = min(len(steps), len(Hs))
    rows, prev_H = [], None
    for i in range(n):
        s = steps[i] if isinstance(steps[i], dict) else {}
        H = Hs[i] if Hs[i] is not None else 0.0
        win = [h for h in Hs[max(0, i - 4):i + 1] if h is not None]
        rows.append([s.get("v_s") or 0.0, s.get("c_s") or 0.0, s.get("e_s") or 0.0, H,
                     float(i), i / max(n - 1, 1),
                     (H - prev_H) if prev_H is not None else 0.0,
                     float(np.var(win)) if len(win) >= 2 else 0.0])
        prev_H = H
    return np.nan_to_num(np.array(rows, dtype=np.float64).reshape(-1, 8))


# ── D2D-Causal sequences ─────────────────────────────────────────────────────
def _clean(h):
    return None if (h is None or (isinstance(h, float) and math.isnan(h))) else h


def causal_rows_main(rec, v20):
    """11 features per step for D2D-Causal under the main protocol (list of lists, may be empty)."""
    steps = rec.get("steps", [])
    Hs = rec.get("step_entropies", [])
    n = min(len(steps), len(Hs)) if Hs else len(steps)
    rows = []
    prev_v = prev_H = None
    v_run = H_run = 0
    for i in range(n):
        s = steps[i]
        vs_r = s.get("v_s")
        vs = vs_r if vs_r is not None else 0.0
        cs = s.get("c_s") or 0.0
        es = s.get("e_s") or 0.0
        Hi = _clean(Hs[i] if i < len(Hs) else None)
        v_delta = (vs - prev_v) if prev_v is not None and vs_r is not None else 0.0
        H_delta = (Hi - prev_H) if prev_H is not None and Hi is not None else 0.0
        v_run = (v_run + 1) if vs_r is not None and vs < v20 else 0
        H_run = (H_run + 1) if Hi is not None and Hi < 0.05 else 0
        win = [Hs[j] for j in range(max(0, i - 4), i + 1) if j < len(Hs) and _clean(Hs[j]) is not None]
        sigma_H = float(np.var(win)) if len(win) >= 2 else 0.0
        rows.append([vs, cs, es, Hi or 0.0, float(i), i / max(n - 1, 1),
                     v_delta, H_delta, float(v_run), float(H_run), sigma_H])
        prev_v = vs if vs_r is not None else prev_v
        prev_H = Hi
    return rows


CAUSAL_NESTED_COLS = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]   # the 11 causal features without s/T


def causal_rows_nested(rec, v20):
    """10 features per step (no s/T) for D2D-Causal under the nested protocol (float32 array)."""
    steps, Hs = rec.get("steps", []), rec.get("step_entropies", [])
    n = min(len(steps), len(Hs))
    rows, prev_v, prev_H, v_run, H_run = [], None, None, 0, 0
    for i in range(n):
        s = steps[i] if isinstance(steps[i], dict) else {}
        vs_raw = s.get("v_s")
        vs = vs_raw if vs_raw is not None else 0.0
        H = _clean(Hs[i])
        v_delta = (vs - prev_v) if (prev_v is not None and vs_raw is not None) else 0.0
        H_delta = (H - prev_H) if (prev_H is not None and H is not None) else 0.0
        v_run = (v_run + 1) if (vs_raw is not None and vs < v20) else 0
        H_run = (H_run + 1) if (H is not None and H < 0.05) else 0
        win = [_clean(Hs[j]) for j in range(max(0, i - 4), i + 1)]
        win = [w for w in win if w is not None]
        rows.append([vs, s.get("c_s") or 0.0, s.get("e_s") or 0.0, H if H is not None else 0.0,
                     float(i), i / max(n - 1, 1), v_delta, H_delta, float(v_run), float(H_run),
                     float(np.var(win)) if len(win) >= 2 else 0.0])
        prev_v = vs if vs_raw is not None else prev_v
        prev_H = H
    return np.nan_to_num(np.array(rows, dtype=np.float32).reshape(-1, 11)[:, CAUSAL_NESTED_COLS])


def v20_of(records):
    """20th percentile of v_s over the given chains (threshold of the low-velocity run feature)."""
    vals = [s["v_s"] for r in records for s in r.get("steps", [])
            if isinstance(s, dict) and s.get("v_s") is not None]
    return float(np.percentile(vals, 20)) if vals else 0.0
