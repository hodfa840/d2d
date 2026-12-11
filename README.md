# D2D: From Diagnostics to Decisions

Code for the AAAI-27 paper **"From Diagnostics to Decisions: Calibrating LLM Reasoning Monitors for Deployment"**
(Hoda Fakharzadehjahromy, Mohammad Moein, Mattias Tiger, Fredrik Heintz).

Reasoning monitors score individual reasoning steps, but deployment needs a decision: continue or abort the
whole chain. Because wrong chains tend to be longer than correct ones, position-independent stopping rules end up
reacting to chain length rather than reasoning quality (the Length-Coverage Confound). **D2D** is a post-hoc
calibration layer that turns step-level diagnostics (hidden-state velocity, coherence and kinematic
inconsistency, step entropy and its dynamics, and the step's position) into position-aware abort decisions,
without retraining or extra calls to the base LLM. **D2D-Inv** is a position-invariant variant for settings where
the length-correctness relation may shift. Policies are scored with AbortAdvantage (AA = TPR on wrong chains
minus FPR on correct chains) and Token-Calibrated AA (TCAA), which weights each abort by the fraction of the
chain it saves.

Project page: https://hodfa840.github.io/d2d. The extended version (paper and supplement in one PDF) is [`paper/d2d_extended.pdf`](paper/d2d_extended.pdf); the supplement alone is [`paper/d2d_supplement.pdf`](paper/d2d_supplement.pdf).

## Install

```bash
conda env create -f environment.yml && conda activate d2d      # or: pip install -r requirements.txt
```

The analysis runs on CPU. D2D-Causal trains a small transformer (a GPU makes it about 10x faster). The
generation/annotation pipeline in `scripts/pipeline/` needs a GPU and the extra packages listed (commented out)
in `requirements.txt`.

## Data

The data is a text-free Hugging Face dataset (per-step signals and labels, no questions or generations):

```bash
huggingface-cli download Hodfa71/d2d --repo-type dataset --local-dir data
```

Scripts read `./data` by default; use `--data-dir PATH` or `export D2D_DATA_DIR=PATH` to change it. Results go to
`./outputs` (`--out-dir` or `D2D_OUT_DIR`). `d2d/data.py` loads each parquet file back into the record dicts used
by the code; the question hash stands in for the question text, so question-grouped folds match the original
runs exactly.

| Path | Content |
|---|---|
| `trajectories/<model>__<bench>.parquet` | the 16 model/benchmark settings of Table 2 |
| `trajectories_pre_hidden/<model>__<bench>.parquet` | five of them before the hidden-state pass (see below) |
| `primary/ds-math-7b-rl__math-hard__n2000.parquet` | primary DS-Math-7B-RL / MATH-Hard set (Table 1, Figures 2-3) |
| `actionability_bench/actionability_bench.parquet` | ActionabilityBench (4,500 MATH-500 traces, five models) |
| `settings.json` | manifest: setting, model, benchmark, file, n, n_correct |

## Reproducing the paper

Runtimes are for a 24-core CPU and one GPU.

| Paper item | Command | Runtime |
|---|---|---|
| Table 1 (build-up ablation, D2D-Inv) | `python scripts/table1_ablation.py` | 1 min |
| Table 2 (16 settings, main protocol) | `python scripts/table2_main.py` (`--no-causal` to skip D2D-Causal) | 10 min CPU without D2D-Causal; ~1 h GPU with it |
| Table 3 (position calibration, Qwen3-8B / GSM8K) | `python scripts/table3_recalibration.py [--prm-scores FILE]` | 1 min |
| Supplement R, Table S13 (nested thresholds) | `python scripts/nested_cv.py` | 20-30 min CPU (16 jobs) |
| | `python scripts/nested_causal.py` | 2-4 h GPU |
| | `python scripts/nested_baselines.py` | 5 min |
| | `python scripts/supp_r_table.py` | seconds |
| Figure 1, panel C | `python scripts/fig1_panel_c.py [--from-json outputs/table2/table2_main.json]` | seconds |
| Figure 2 (actionability gap) | `python scripts/fig2_gap.py` (after Table 1) | 30 s |
| Figure 3 (operating points, coefficients) | `python scripts/fig3_results.py` | 3 min GPU |
| ActionabilityBench (Table S8) | `python scripts/evaluate_actionability_bench.py [--no-causal]` | 1 min CPU without D2D-Causal; ~20 min GPU with it |

Every script prints its numbers and writes JSON (and, for tables, a LaTeX body) under `outputs/`.

### Threshold protocols

* **Main tables** (`d2d/protocol_main.py`): 5-fold CV; the abort threshold tau is a hyperparameter tuned on each
  validation fold (maximum AA), and TCAA is reported at that tau.
* **Supplement R** (`d2d/protocol_nested.py`): nested, question-grouped CV; tau is chosen on inner out-of-fold
  predictions of the training folds only (or on the training chains for rules without fitted parameters), then
  the held-out fold is scored once; 3 seeds x 5 outer folds; no feature uses the realized chain length.

### Data versions behind Table 2

For Qwen3-8B (GSM8K, ARC-C, GPQA-Diamond) and R1-Distill-Llama-8B (MATH-Hard, GSM8K), the vLLM-generated chains
received their hidden-state signals (v_s, c_s, e_s) in a later teacher-forced pass. The paper's D2D-LogReg, D2D-Inv
and D2D-Causal cells for these five settings were computed on the chains before that pass (the three signals were
absent and enter as 0). These versions are released as `trajectories_pre_hidden/`; `scripts/table2_main.py` uses
them for the D2D columns of those five rows (`--no-pre-hidden` switches this off), and so does the D2D-LogReg
reference row of Table 3. Everything else, including Supplement R, uses the main files.

### Exactness and versions

* `nested_cv.py` and `nested_baselines.py` reproduce the Supplement R numbers exactly with **scikit-learn 1.5.2**
  (the pinned version). Other versions change `StratifiedGroupKFold` shuffling and give slightly different folds.
* Table 2 was computed with **scikit-learn 1.9.0** (`pip install scikit-learn==1.9.0`). With it, the any-step,
  entropy TCAA, D2D-LogReg and D2D-Inv cells of all 16 rows reproduce the printed values (four printed cells
  are half-way values, e.g. 45.5, rounded half to even). With 1.5.2 the weighted logistic regression of D2D-Inv
  differs by up to a few pp; the other columns are identical under both versions.
* Table 2's Entropy AA column uses percentile thresholds of the step entropies
  (`d2d.baselines.entropy_youden_pct`) and reproduces 14 of 16 printed values; the two others (DS-Math-7B-RL /
  MATH-Hard, Qwen2.5 / ARC-C) were computed on other chain sets of the same model (a 500-chain run and a
  train-split run). The Entropy TCAA column uses `entropy_youden`, as in the paper.
* D2D-Causal depends on the GPU, CUDA and torch versions; expect differences of 1-2 pp.
* Table 1's D2D-Inv row was run with folds grouped by Python's per-process salted string hash of the question,
  which cannot be recreated; with deterministic question ids the script gives +30.4 (paper +31.8).
* Table 3's D2D-LogReg row (+51.5) reproduces exactly. Its +Position rows use `GroupKFold` by question. Its fold order depends on the group labels, and the
  release replaces question texts by hashes, so these two cells can differ by 1-2 pp from the paper. The PRM rows
  need per-step Math-Shepherd scores, which require the step texts: run `scripts/pipeline/prm_score.py` on a
  regenerated `annotated.json` (GPU).
* CoDE-Stop needs per-chain "Wait"-checkpoint probes from `scripts/pipeline/codestop_probe.py` (GPU, needs the
  generations). Put the resulting `<name>_probes.json` files in `outputs/codestop/`; `table2_main.py` and
  `nested_baselines.py` pick them up.

## Regenerating the data (GPU)

`scripts/pipeline/` holds the generation and annotation pipeline: HF-transformers generation with hidden-state
hooks (`generate_hf.py`, `generate_primary.py`), vLLM generation (`generate_vllm.py`) followed by a teacher-forced
pass that adds the hidden-state signals (`add_flow_features.py`), teacher forcing to restore TheoremQA step
entropies (`teacher_force_entropy.py`), the CoDE-Stop probe (`codestop_probe.py`), PRM scoring (`prm_score.py`),
merging runs (`merge_annotated.py`) and conversion to the released parquet schema (`to_parquet.py`). Steps end at
`.`, `!`, `?` or a newline, with the same rule for every model. Each script's docstring lists the settings it
produced and an example command. `scripts/build_actionability_bench.py` builds ActionabilityBench from the
pipeline outputs.

## Code layout

```
d2d/
  data.py            dataset loader (parquet -> record dicts), the 16 settings
  features.py        per-step features
  calibrators.py     D2D-LogReg, D2D-Inv (length-decile weights), PCE
  causal.py          D2D-Causal (causal transformer)
  baselines.py       any-step, window, entropy rule, CoDE-Stop
  metrics.py         AA, TCAA, standard errors
  protocol_main.py   main-table threshold protocol
  protocol_nested.py nested threshold protocol (Supplement R)
  actionability.py   ActionabilityBench construction and evaluation
  pipeline/          generation and annotation (GPU)
scripts/             one script per table / figure, plus scripts/pipeline/
figures/             hand-drawn Figure 1 (panels A-B); panel C is filled by scripts/fig1_panel_c.py
paper/               supplementary material
```

## Citation

```bibtex
@inproceedings{fakharzadehjahromy2027d2d,
  title     = {From Diagnostics to Decisions: Calibrating {LLM} Reasoning Monitors for Deployment},
  author    = {Fakharzadehjahromy, Hoda and Moein, Mohammad and Tiger, Mattias and Heintz, Fredrik},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  pages     = {TBD}
}
```

## License

MIT (see [LICENSE](LICENSE)). The source benchmarks and models keep their own licenses.
