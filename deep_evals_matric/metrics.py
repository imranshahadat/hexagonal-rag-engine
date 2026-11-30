from __future__ import annotations
from .types import EvalResult, MetricStats, MetricCategory

# Configuration for thresholds
METRIC_THRESHOLDS: dict[str, float] = {
    "contextual_relevancy": 0.5,
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "correctness": 0.7,
    "latency": 1000.0, # Example: pass if under 1s
    "security_prompt_injection": 1.0,
    "security_pii_leakage": 1.0,
    "retrieval_keyword": 1.0, # Binary
}

def aggregate_results(results: list[EvalResult]) -> dict[str, MetricStats]:
    stats: dict[str, MetricStats] = {}
    
    # Initialize stats based on known metrics in results
    all_metric_keys: set[str] = set()
    for r in results:
        all_metric_keys.update(r.scores.keys())

    for key in all_metric_keys:
        # Determine category and display name dynamically or via config
        category = _guess_category(key)
        threshold = METRIC_THRESHOLDS.get(key, 0.7)
        
        stats[key] = MetricStats(
            category=category,
            display_name=key.replace("_", " ").title(),
            threshold=threshold
        )

    for r in results:
        for key, score in r.scores.items():
            if key not in stats: continue
            
            s = stats[key]
            s.total += 1
            s.sum_score += score
            
            # Pass rule: score >= threshold
            if score >= s.threshold:
                s.passed += 1
                
    return stats

def _guess_category(key: str) -> MetricCategory:
    if "retrieval" in key: return MetricCategory.DATASET_RETRIEVER
    if "latency" in key: return MetricCategory.LATENCY
    if "security" in key: return MetricCategory.SECURITY
    if "relevancy" in key or "faithfulness" in key: return MetricCategory.RETRIEVER
    return MetricCategory.GENERATOR




# In metrics.py
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models.base_model import DeepEvalBaseLLM

# You'll need a wrapper for your specific LLM provider (e.g., OpenAI/Gemini)
# class MyLLM(DeepEvalBaseLLM): ... 

def calculate_deepeval_metrics(
    question: str, 
    actual_output: str, 
    retrieval_context: list[str], 
    expected_output: str
) -> dict[str, float]:
    """Runs DeepEval metrics and returns a dictionary of scores."""
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=retrieval_context,
        expected_output=expected_output
    )

    metrics = [
        AnswerRelevancyMetric(threshold=0.7),
        FaithfulnessMetric(threshold=0.7),
        ContextualRelevancyMetric(threshold=0.5)
    ]

    scores = {}
    for metric in metrics:
        try:
            metric.measure(test_case)
            scores[metric.__name__.lower()] = metric.score
        except Exception as e:
            print(f"Metric {metric.__name__} failed: {e}")
            scores[metric.__name__.lower()] = 0.0
            
    return scores