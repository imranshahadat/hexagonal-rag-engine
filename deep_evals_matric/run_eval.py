import asyncio
from pathlib import Path
from deep_evals_matric.types import load_dataset_from_source, ScoringMode
from deep_evals_matric.agents import StubRagAgent # Or your RealRagAgent
from deep_evals_matric.evaluator import Evaluator
from deep_evals_matric.reporter import Reporter

async def main():
    # 1. Load Data
    dataset_path = Path("eval_dataset_source.json")
    cases = load_dataset_from_source(dataset_path)
    
    # 2. Initialize Agent 
    # Note: For Full evaluation, ensure your agent supports 'full' mode
    agent = StubRagAgent(mode="full", top_k=4) 
    
    # 3. Run Evaluation
    evaluator = Evaluator(agent)
    print(f"Evaluating {len(cases)} cases...")
    results = await evaluator.run_batch(cases)

    # 4. Report
    reporter = Reporter(results)
    reporter.print_table()
    
    # Optional: Save detailed results for debugging
    # reporter.save_experiment(Path("experiment_v1.jsonl"), "UN_CAAC_Baseline")

if __name__ == "__main__":
    asyncio.run(main())