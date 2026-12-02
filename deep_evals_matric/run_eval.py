"""Quick end-to-end evaluation run over the golden datasets.

Run from the repository root::

    python -m deep_evals_matric.run_eval

Evaluates every dataset in ``golden_dataset/`` with the real pipeline
agent (embedding provider -> Qdrant vector store -> chat LLM, all wired
from ``.env``) and the judge configured in the environment. When no judge
key is configured, judge-based metrics are skipped with a warning. Results
are written to ``results/run_<timestamp>/`` — one JSON per dataset plus
``final_results.json`` — and each run is appended to ``history.json``.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from .bootstrap import build_default_agent
from .config import EvalConfigError, JudgeConfig
from .judge import create_judge
from .pipeline import PipelineOptions, run_evaluation
from .reporter import print_file_summary, print_final_summary, print_history_note

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "golden_dataset"


async def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    judge_config = JudgeConfig.from_env()
    judge = create_judge(judge_config) if judge_config is not None else None
    if judge_config is None:
        logger.warning("No judge provider configured; LLM-judge metrics will be skipped.")

    try:
        agent = build_default_agent(top_k=4, mode="dataset")
    except EvalConfigError as exc:
        logger.error("Agent pipeline configuration error: %s", exc)
        return 2

    dataset_paths = sorted(DEFAULT_DATASET_DIR.glob("*.json"))
    options = PipelineOptions(results_dir=REPO_ROOT / "results")

    pipeline = await run_evaluation(dataset_paths, agent, judge, options=options)

    for record in pipeline.file_records:
        print_file_summary(record)
    print_final_summary(pipeline.final)
    if pipeline.history_path is not None and pipeline.history_entry is not None:
        print_history_note(pipeline.history_path, pipeline.history_entry.run_index)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
