# `golden_dataset/` — Curated Evaluation Datasets

## Purpose
Stores ground-truth JSON benchmark datasets consumed by `deep_evals_matric` (and `tests/deepeval/` when uncommented) to evaluate retrieval accuracy and generator faithfulness/correctness against documents ingested from `mydoc/`.

## File-by-File Breakdown

| File | Schema Format | Scoring Mode | Contents & Role |
| :--- | :--- | :--- | :--- |
| `Golden_Retriver.json` | `test_cases` array (`id`, `source_doc`, `tier`, `test_type`, `question`, `ground_truth`, `expected_evidence_keywords`) | `retrieval_only` (auto-detected by `types.py::_parse_scoring_mode`) | Dataset `Mixed_UN_CAAC_S_2026_728_and_Imran_Ali_CV_Retriever_Eval`. Tests verbatim lookup, entity attribution, paraphrase/vocabulary mismatch, and negative controls across UN report `S/2026/728` and `Imran.pdf`. Skips LLM generation and scores deterministic `retrieval_keyword` + `latency`. |
| `afghanistan_caac_s_2026_728_eval.json` | `eval_samples` array (`id`, `question`, `ground_truth`, `contexts`, `question_type`) | `full` (default when `scoring_mode` omitted) | Dataset `afghanistan_caac_s_2026_728_eval` (v3). Tests extraction, metadata, multi-hop, numeric reasoning, and abstention (unanswerable questions) against UN report `S/2026/728`. Drives full LLM-judge scoring (`answer_relevancy`, `faithfulness`, `correctness`, `contextual_relevancy`, `security_pii_leakage`, `latency`). |

## Connections & Data Flow
- **Upstream callers:** `deep_evals_matric/cli.py` (default `--dataset golden_dataset/`), `deep_evals_matric/run_eval.py` (`DEFAULT_DATASET_DIR`), `deep_evals_matric/types.py::load_dataset()`, and `scripts/validate_golden_cases.py` (currently commented out).
- **Downstream relationship:** Questions target content originally sourced from PDFs in `mydoc/` (`n2622546.pdf` = UN S/2026/728, `Imran.pdf` = CV) that must be ingested into Qdrant before running evaluations.

## How to Run
```bash
# Evaluate all golden datasets with the real pipeline
uv run python -m deep_evals_matric.run_eval

# Evaluate only the retriever dataset (no judge LLM needed)
uv run python -m deep_evals_matric.cli --dataset golden_dataset/Golden_Retriver.json --stages retrieval,latency

# Evaluate only the generator dataset
uv run python -m deep_evals_matric.cli --dataset golden_dataset/afghanistan_caac_s_2026_728_eval.json --judge openrouter
```
