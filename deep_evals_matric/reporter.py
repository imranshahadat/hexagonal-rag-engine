from __future__ import annotations
import json
from pathlib import Path
from .types import EvalResult
from .metrics import aggregate_results

class Reporter:
    def __init__(self, results: list[EvalResult]):
        self.results = results
        self.stats = aggregate_results(results)

    def print_table(self) -> None:
        print("=" * 80)
        print(f"{'Metric':<30} {'Avg Score':>10} {'Pass Rate':>10} {'Passed/Total':>15}")
        print("-" * 80)
        
        for _, stat in self.stats.items():
            avg = f"{stat.average_score:.3f}" if stat.average_score is not None else "N/A"
            rate = f"{stat.pass_rate * 100:.1f}%" if stat.pass_rate is not None else "N/A"
            count = f"{stat.passed}/{stat.total}"
            
            print(f"{stat.display_name:<30} {avg:>10} {rate:>10} {count:>15}")
        
        print("=" * 80)

    def save_experiment(self, path: Path, name: str) -> None:
        data = {
            "experiment_name": name,
            "metrics": {
                k: {
                    "average_score": v.average_score,
                    "pass_rate": v.pass_rate,
                    "total": v.total
                } for k, v in self.stats.items()
            },
            "overall_cases": len(self.results)
        }
        path.write_text(json.dumps(data, indent=2))
        print(f"Experiment saved to {path}")