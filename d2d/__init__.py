"""D2D (Diagnostics to Decisions): deployment-aware calibration of LLM reasoning monitors.

Code for "From Diagnostics to Decisions: Calibrating LLM Reasoning Monitors for Deployment" (AAAI-27).
Modules: data (dataset loader), features, calibrators (D2D-LogReg / D2D-Inv / PCE), causal (D2D-Causal),
baselines (any-step, entropy rule, CoDE-Stop), metrics (AA, TCAA), protocol_main and protocol_nested
(threshold protocols), actionability (ActionabilityBench), pipeline (GPU generation and annotation).
"""
__version__ = "1.0.0"
