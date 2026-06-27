# MMLU-SESS Pipeline — Single-Turn Non-Math (MMLU Humanities/Social Science)

## What This Is
The **non-math single-turn SESS pipeline** testing SESS on MMLU multiple-choice questions across humanities, social science, and language subjects. This experiment answers: "Does difficulty only win because GSM8K is math?"

## Research Context
GSM8K showed difficulty winning — but math has an inherent difficulty gradient. MMLU tests knowledge-based QA where "difficulty" is less clear-cut. This validates disc+var on single-turn non-math.

## Results (Test Run with qwen3:1.7b)
| Method | Eval | Test | Gap |
|---|---|---|---|
| sess_wrep_difficulty | 73.3% | **66.7%** | -6.7% |
| sess_wrep_discrimination | 73.3% | **66.7%** | -6.7% |
| sess_wrep_variance | 73.3% | **66.7%** | -6.7% |
| sess_wrep_disc_var | 80.0% | **66.7%** | -13.3% |
| sess_rep | 86.7% | 57.1% | -29.5% |

**Finding**: On non-math single-turn, difficulty loses its advantage. All weighted methods tie at 66.7%. disc_var had highest eval (80%) showing it selects the most informative subset. sess_rep (pure coverage) overfits badly.

## MMLU Subjects Used
- philosophy, world_religions, prehistory
- high_school_us_history, high_school_european_history
- sociology, high_school_psychology, human_sexuality
- logical_fallacies, miscellaneous

## Paper-Scale Configuration Needed
- **Target model**: `llama3.1:8b` (and `qwen2.5:7b` for validation)
- **Optimizer model**: `qwen2.5:14b`
- **Questions**: 200 (currently 70)
- **Prompts**: 10 (currently 6)
- **OPRO steps**: 8 (currently 3)
- **Budget k**: 30-50 (currently 15)
- **Random seeds**: 3 runs
- **PARALLEL_CALLS**: 2

## Key Differences from GSM8K Pipeline
- `ollama_client.py` uses `extract_choice()` for A/B/C/D answers (not `extract_number()`)
- `data_loader.py` loads from HuggingFace `cais/mmlu` dataset
- `optimizer.py` meta-prompt targets "humanities and social science" not "math"
- Prompt templates ask for letter answers, not numerical
- `matrix_builder.py` is minimal (save/load only) — matrix built in run_pipeline.py

## Key Files
- `config.py` — MMLU_SUBJECTS list, same SESS parameters
- `data_loader.py` — Loads MMLU from HuggingFace, stratified split by subject
- `ollama_client.py` — Multiple-choice answer extraction
- `optimizer.py` — OPRO adapted for MC questions
- `run_pipeline.py` — Full pipeline with inline matrix building
- Other files (signals.py, sess_selector.py) copied from sess-pipeline

## Cross-Experiment Summary (All 4 Pipelines)
| Method | GSM8K (Math) | MMLU (Non-Math) | MT-Bench 2T | Extended 3-4T |
|---|---|---|---|---|
| sess_wrep_disc_var | 80.0% | **66.7%** | **7.5** | **8.5** |
| sess_wrep_difficulty | **90.0%** | **66.7%** | 6.8 | **8.5** |
| sess_rep | 85.0% | 57.1% | 7.0 | 8.3 |
| sess_wrep_discrimination | 80.0% | **66.7%** | 6.5 | 8.4 |
| sess_wrep_variance | 80.0% | **66.7%** | 6.8 | 8.4 |

**Paper narrative**: disc+var is the most robust signal — ties or wins everywhere except math. Difficulty only dominates when the benchmark has an inherent difficulty gradient.
