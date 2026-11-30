# deep_evals_matric — Production RAG Evaluation Harness (final delivery)

## What is in this folder

- `deep_evals_matric/` — the fixed, production-grade evaluation package
- `pyrightconfig.json` — strict-mode config to verify this folder standalone:
  `pyright --pythonpath /path/to/venv/bin/python` (run inside this folder)
- `ruff.toml` — matching lint config so `ruff check deep_evals_matric` is
  clean standalone too (mirrors the repository's settings)
- `sample_results_run/` — example output of TWO consecutive runs, showing the
  full results layout (see below)
- `deep_evals_matric_prod.zip` — all of the above as one archive

## How results are stored (every run, automatically)

```
results/
├── history.json                  # EVERY run ever — run #1, #2, #3 ... in order
├── run_20261130_090214/          # 1st run (never overwritten)
│   ├── Golden_Retriver_results.json
│   ├── afghanistan_caac_s_2026_728_eval_results.json
│   └── final_results.json
└── run_20261130_090216/          # 2nd run (its own directory)
    ├── ...
    └── final_results.json
```

- **Per-dataset file** (`<name>_results.json`): every case record — question,
  expected/actual answer, latency, retrieved context, per-metric scores,
  pass/fail and errors — plus a per-metric summary table.
- **`final_results.json`**: that run's combined final results across all
  dataset files.
- **`history.json`**: one appended entry per run (`run_index` 1, 2, 3, ...) with
  timing, mode, agent, judge model, versions, per-dataset metric summaries and
  the overall metric summary — enough to compare run 1 vs run 2 vs run 3
  without opening the run directories. Written atomically; a corrupt file is
  backed up (`history_corrupt_<timestamp>.json`) and restarted, never
  destroying your runs.

Already have run directories from before this version? Import them for free
(no agent run, no API calls):

```bash
python -m deep_evals_matric.cli --sync-history   # rebuilds results/history.json
                                                # from all run_* directories,
                                                # chronological, renumbered 1..N
```

## Run it

```bash
python -m deep_evals_matric.run_eval                      # quick run
python -m deep_evals_matric.cli --dataset golden_dataset/  # all datasets
python -m deep_evals_matric.cli --judge openrouter        # OpenRouter judge
python -m deep_evals_matric.cli --judge vercel            # Vercel AI Gateway
python -m deep_evals_matric.cli --judge mock --mode full  # offline/CI
```

Judge keys: `OPENROUTER_API_KEY` / `VERCEL_API_KEY` / `OPENAI_API_KEY` /
`DEEPEVAL_JUDGE_API_KEY` (+ optional base URL / model overrides — see
`deep_evals_matric/README.md`).
