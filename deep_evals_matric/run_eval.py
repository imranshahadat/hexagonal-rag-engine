"""Quick end-to-end evaluation run over the golden datasets.

Run from the repository root::

    python -m deep_evals_matric.run_eval

Evaluates every dataset in ``golden_dataset/`` with the stub agent and the
judge configured in the environment (none -> judge metrics are skipped with
a warning; ``--judge mock``-style offline runs use ``python -m
deep_evals_matric.cli --judge mock`` instead). Results are written to
``results/run_<timestamp>/`` — one JSON per dataset plus ``final_results.json``.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .agents import StubRagAgent
from .config import JudgeConfig
from .judge import create_judge
from .pipeline import PipelineOptions, run_evaluation
from .reporter import print_file_summary, print_final_summary, print_history_note

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "golden_dataset"


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    judge_config = JudgeConfig.from_env()
    judge = create_judge(judge_config) if judge_config is not None else None
    if judge_config is None:
        logger.warning("No judge provider configured; LLM-judge metrics will be skipped.")

    dataset_paths = sorted(DEFAULT_DATASET_DIR.glob("*.json"))
    options = PipelineOptions(results_dir=REPO_ROOT / "results")

    pipeline = await run_evaluation(dataset_paths, StubRagAgent(), judge, options=options)

    for record in pipeline.file_records:
        print_file_summary(record)
    print_final_summary(pipeline.final)
    if pipeline.history_path is not None and pipeline.history_entry is not None:
        print_history_note(pipeline.history_path, pipeline.history_entry.run_index)


if __name__ == "__main__":
    asyncio.run(main())
