"""
End-of-run report: AUROC ablation table + flow feature statistics.

Called by the generation scripts once all chains are annotated. Writes
auroc_results.json and flow_stats.json next to annotated.json. This is a
quick diagnostic of the per-step signals, not the D2D evaluation.

Ablation sequence:
  A: entropy-only          [H_s, dH_s, sigma2_s]
  B: velocity + kinematic  [v_s, e_s]              — flow without coherence
  C: coherence only        [c_s]                   — key novelty check
  D: full flow             [v_s, c_s, e_s]
  E: full flow + entropy   [H_s, dH_s, sigma2_s, v_s, c_s, e_s]

Checks printed:
  - AUROC(E) >= AUROC(A) + 0.03  [combined signal beats entropy]
  - AUROC(D) >= AUROC(B) + 0.01  [coherence contributes beyond vel+kinematic]
  - AUROC(C) > 0.50              [coherence alone above chance]
"""

import json
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


# ── Feature extraction ────────────────────────────────────────────────────────

ABLATIONS = {
    "A_entropy_only":      ["H_s", "dH_s", "sigma2_s"],
    "B_vel_kinematic":     ["v_s", "e_s"],
    "C_coherence_only":    ["c_s"],
    "D_full_flow":         ["v_s", "c_s", "e_s"],
    "E_full_flow_entropy": ["H_s", "dH_s", "sigma2_s", "v_s", "c_s", "e_s"],
}


def extract_features(records, ablation_keys):
    """
    Build (X, y) from records.
    One row per step; y = chain-level correctness (propagated to all steps).
    Returns X (n_steps, n_feats), y (n_steps,), and metadata list.
    """
    X_rows, y_rows, meta = [], [], []

    for rec in records:
        correct = int(rec.get("correct", False))
        features = rec.get("features", [])

        for step_idx, feat in enumerate(features):
            row = []
            for key in ablation_keys:
                val = feat.get(key)
                row.append(val if val is not None else 0.0)
            X_rows.append(row)
            y_rows.append(correct)
            meta.append({"id": rec["id"], "step": step_idx})

    return np.array(X_rows, dtype=float), np.array(y_rows, dtype=float), meta


# ── AUROC computation ─────────────────────────────────────────────────────────

def compute_auroc(X, y, n_splits=5, seed=42):
    """Stratified k-fold logistic regression AUROC."""
    if len(np.unique(y)) < 2:
        return None
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=500, random_state=seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    auroc_scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        X_tr = scaler.fit_transform(X_tr)
        X_va = scaler.transform(X_va)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_va)[:, 1]
        auroc_scores.append(roc_auc_score(y_va, proba))

    return float(np.mean(auroc_scores))


# ── Defect onset gap ──────────────────────────────────────────────────────────

def compute_onset_gap(records):
    """
    For each record, find:
      entropy_onset   = first step with entropy anomaly (any collapse flag)
      flow_onset      = first step with any flow defect
    Returns mean onset step for each, and mean gap (entropy - flow).
    Positive gap = flow detects earlier.
    """
    entropy_onsets, flow_onsets, gaps = [], [], []

    for rec in records:
        if not rec.get("correct", True):
            ent_onset = rec.get("collapse_onset")
            flow_onset = rec.get("flow_defect_onset")

            if ent_onset is not None:
                entropy_onsets.append(ent_onset)
            if flow_onset is not None:
                flow_onsets.append(flow_onset)
            if ent_onset is not None and flow_onset is not None:
                gaps.append(ent_onset - flow_onset)

    return {
        "mean_entropy_onset": float(np.mean(entropy_onsets)) if entropy_onsets else None,
        "mean_flow_onset":    float(np.mean(flow_onsets))    if flow_onsets    else None,
        "mean_gap":           float(np.mean(gaps))           if gaps           else None,
        "n_compared":         len(gaps),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_scoring(records, output_path=None):
    """
    Run all five ablations and print the AUROC table.
    Returns results dict.
    """
    results = {}

    print("\n" + "=" * 60)
    print("AUROC TABLE (5-fold stratified logistic regression)")
    print("Labels: chain-outcome correctness propagated to steps")
    print("=" * 60)
    print(f"{'Ablation':<28}  {'Features':<35}  {'AUROC':>6}")
    print("-" * 75)

    for name, keys in ABLATIONS.items():
        X, y, _ = extract_features(records, keys)
        if X.shape[0] < 20:
            print(f"{name:<28}  {'(insufficient data)':<35}  {'N/A':>6}")
            results[name] = None
            continue
        auroc = compute_auroc(X, y)
        feat_str = ", ".join(keys)
        print(f"{name:<28}  {feat_str:<35}  {auroc:.4f}" if auroc else
              f"{name:<28}  {feat_str:<35}  {'N/A':>6}")
        results[name] = auroc

    print("=" * 60)

    # Go/no-go checks
    A = results.get("A_entropy_only")
    B = results.get("B_vel_kinematic")
    C = results.get("C_coherence_only")
    D = results.get("D_full_flow")
    E = results.get("E_full_flow_entropy")

    print("\nCHECKS:")
    print("  [Primary]")
    if E and A:
        gap_EA = E - A
        verdict = "GO" if gap_EA >= 0.03 else ("WEAK" if gap_EA >= 0.01 else "NO-GO")
        print(f"  * E vs A (entropy+flow >= entropy+0.03): {gap_EA:+.4f}  {verdict}")
    print("  [Secondary]")
    if D and B:
        gap_DB = D - B
        verdict = "STRONG" if gap_DB >= 0.02 else ("PASS" if gap_DB >= 0.01 else "WEAK")
        print(f"    D vs B (coherence adds >=+0.01 over v+e): {gap_DB:+.4f}  {verdict}")
    if C:
        verdict = "STRONG" if C > 0.55 else ("PASS" if C > 0.50 else "WEAK")
        print(f"    C alone above chance (>0.50):              {C:.4f}  {verdict}")

    # Onset gap
    onset = compute_onset_gap(records)
    print(f"\nDEFECT ONSET GAP (n={onset['n_compared']} wrong chains):")
    print(f"  Mean entropy onset:  {onset['mean_entropy_onset']}")
    print(f"  Mean flow onset:     {onset['mean_flow_onset']}")
    print(f"  Mean gap (ent-flow): {onset['mean_gap']}  "
          f"({'GO' if onset['mean_gap'] and onset['mean_gap'] >= 1 else 'NO-GO'} — criterion: >=1 step)")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({"auroc": results, "onset": onset}, f, indent=2)

    return results, onset


def report_flow_statistics(records, output_path=None):
    """
    Compute and print the flow feature statistics table.

    Shows correct vs wrong chain separation for each feature with
    Cohen's d effect size and Mann-Whitney U p-value.
    """
    correct_recs = [r for r in records if r.get("correct")]
    wrong_recs   = [r for r in records if not r.get("correct")]

    features = [
        ("c_s", "Layer coherence (c_s)",   True),   # higher = better
        ("v_s", "Layer velocity  (v_s)",   False),  # lower = better
        ("e_s", "Kinematic incon (e_s)",   False),  # lower = better
    ]
    # also add entropy if present
    if records and records[0].get("features") and records[0]["features"][0].get("H_s") is not None:
        features = [("H_s", "Entropy          (H_s)", False)] + list(features)

    def step_vals(recs, key):
        # pull from steps dict (flow) or features dict (entropy)
        vals = []
        for r in recs:
            for s in r.get("steps", []):
                v = s.get(key)
                if v is not None:
                    vals.append(v)
            if not vals or key in ("H_s", "dH_s", "sigma2_s"):
                for f in r.get("features", []):
                    v = f.get(key)
                    if v is not None:
                        vals.append(v)
        return np.array(vals) if vals else None

    def cohens_d(a, b):
        pooled_std = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
        return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0.0

    print("\n" + "=" * 80)
    print("FLOW FEATURE STATISTICS — Correct vs Wrong Chains")
    print(f"  N chains: {len(correct_recs)} correct, {len(wrong_recs)} wrong")
    print("=" * 80)
    print(f"{'Feature':<26} {'Correct mean±std':>18} {'Wrong mean±std':>18} "
          f"{'Cohen d':>9} {'p-value':>10} {'sig':>4}")
    print("-" * 90)

    stats_out = {}
    for key, label, higher_better in features:
        c_vals = step_vals(correct_recs, key)
        w_vals = step_vals(wrong_recs,   key)
        if c_vals is None or w_vals is None or len(c_vals) < 5 or len(w_vals) < 5:
            print(f"{label:<26} {'(insufficient data)':>40}")
            continue

        cm, cs = np.mean(c_vals), np.std(c_vals)
        wm, ws = np.mean(w_vals), np.std(w_vals)
        d = cohens_d(c_vals, w_vals)
        _, p = scipy_stats.mannwhitneyu(c_vals, w_vals, alternative="two-sided")

        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        direction = "+" if (higher_better and d > 0) or (not higher_better and d < 0) else "x"
        print(f"{label:<26} {cm:8.4f}±{cs:.4f}   {wm:8.4f}±{ws:.4f}   "
              f"{d:+8.3f}   {p:10.4f}  {sig} {direction}")

        stats_out[key] = {"correct_mean": float(cm), "correct_std": float(cs),
                          "wrong_mean": float(wm),   "wrong_std":   float(ws),
                          "cohens_d": float(d),       "p_value":     float(p),
                          "significant": bool(p < 0.05), "direction_ok": direction == "+"}

    print("=" * 80)
    print("  + = direction matches hypothesis  |  *p<0.05  **p<0.01  ***p<0.001")

    # Coherence-specific summary
    if "c_s" in stats_out:
        c = stats_out["c_s"]
        gap = c["correct_mean"] - c["wrong_mean"]
        print(f"\n  c_s gap: {gap:+.4f}  (d={c['cohens_d']:+.3f}  p={c['p_value']:.4f})")
        if c["direction_ok"] and c["significant"]:
            print("  Cross-layer coherence separates correct/wrong chains: CONFIRMED")
        elif c["direction_ok"] and not c["significant"]:
            print("  Direction correct but not significant — more data needed")
        else:
            print("  WARNING: coherence direction unexpected — re-check features")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(stats_out, f, indent=2)

    return stats_out


def full_report(records, out_dir=None):
    """
    Run both the AUROC ablation table and the flow statistics table.
    Called once when a generation run completes.
    """
    auroc_path = str(Path(out_dir) / "auroc_results.json") if out_dir else None
    stats_path = str(Path(out_dir) / "flow_stats.json")    if out_dir else None

    auroc_results, onset = run_scoring(records, output_path=auroc_path)
    flow_stats           = report_flow_statistics(records, output_path=stats_path)

    # Summary
    A = auroc_results.get("A_entropy_only")
    E = auroc_results.get("E_full_flow_entropy")
    c_sig = flow_stats.get("c_s", {}).get("significant", False)
    c_dir = flow_stats.get("c_s", {}).get("direction_ok", False)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    checks = []
    if E and A:
        checks.append(("Combined flow+entropy beats entropy alone (≥+0.03)",
                        E - A >= 0.03, f"E-A = {E-A:+.4f}"))
    if c_sig and c_dir:
        checks.append(("c_s separates chains (significant, right direction)",
                        True, f"p={flow_stats['c_s']['p_value']:.4f}  d={flow_stats['c_s']['cohens_d']:+.3f}"))
    elif c_dir:
        checks.append(("c_s direction correct (not yet significant)",
                        False, "more data or larger model may help"))
    else:
        checks.append(("c_s direction check", False, "unexpected — re-examine"))

    if onset.get("mean_gap") and onset["mean_gap"] >= 1:
        checks.append(("Flow detects defects earlier than entropy (≥1 step)",
                        True, f"gap = {onset['mean_gap']:.1f} steps"))

    all_pass = all(ok for _, ok, _ in checks)
    for desc, ok, detail in checks:
        print(f"  {'[ok]' if ok else '[--]'} {desc}")
        print(f"       {detail}")

    print()
    E_A_gap = (auroc_results.get("E_full_flow_entropy") or 0) - (auroc_results.get("A_entropy_only") or 0)
    if E_A_gap >= 0.03:
        print("  Entropy+flow beats entropy alone by >= 0.03 AUROC.")
    elif E_A_gap >= 0.01:
        print("  Entropy+flow beats entropy alone by 0.01-0.03 AUROC.")
    elif any(ok for _, ok, _ in checks):
        print("  Some checks pass; coherence contribution unclear.")
    else:
        print("  No check passed; recheck feature extraction and thresholds.")

    return {"auroc": auroc_results, "onset": onset, "flow_stats": flow_stats}


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python -m d2d.pipeline.score_steps <annotated.json>")
    path = sys.argv[1]
    out_dir = str(Path(path).parent)
    with open(path) as f:
        records = json.load(f)
    full_report(records, out_dir=out_dir)
