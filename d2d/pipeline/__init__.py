"""GPU generation and annotation pipeline that produced the D2D reasoning chains.

Modules:
  load_data          benchmark loading and per-model prompt templates
  extract_entropy    step segmentation and per-token / per-step entropies
  extract_flow       hidden-state hooks giving the step signals v_s, c_s, e_s
  annotate_collapse  answer extraction, scoring, collapse and flow-defect onsets
  score_steps        AUROC ablation and flow statistics printed after a run

Entry points live in ``scripts/pipeline/``. Nothing heavy is imported here.
"""
