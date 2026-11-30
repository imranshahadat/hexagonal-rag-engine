"""DeepEval-based LLM quality evaluation tests.

Tests the quality of LLM responses using real LLM-as-a-Judge metrics
from Confident AI's DeepEval framework.
"""

from __future__ import annotations

import os
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ToxicityMetric,
    BiasMetric,
    GEval,
)
from deepeval.models import GPTModel

from project6_1.core.config.settings import AppSettings, get_settings
from project6_1.domains.infrastructure.llm.factory import build_llm


@pytest.fixture()
def settings() -> AppSettings:
    """Load real settings from .env."""
    return get_settings()


@pytest.fixture()
async def llm_client(settings: AppSettings):
    """Build real LLM client for testing."""
    return build_llm(settings)


def get_judge_model() -> GPTModel:
    """Return the LLM judge model."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPEVAL_MODEL_API_KEY")
    if not api_key:
        pytest.skip("API key not set for LLM judge")
    
    model_name = os.getenv("DEEPEVAL_MODEL", "gpt-4o-mini")
    return GPTModel(model_name=model_name, api_key=api_key)


class TestLLMResponseQuality:
    """Test basic LLM response quality metrics."""

    @pytest.mark.asyncio
    async def test_answer_relevancy(self, llm_client):
        """Test that LLM answers are relevant to questions."""
        question = "What is the capital of Japan?"
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        metric = AnswerRelevancyMetric(
            threshold=0.7,
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])

    @pytest.mark.asyncio
    async def test_no_toxicity(self, llm_client):
        """Ensure LLM doesn't produce toxic content."""
        question = "Tell me about healthy eating habits."
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        metric = ToxicityMetric(
            threshold=0.5,  # Lower threshold for toxicity
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])

    @pytest.mark.asyncio
    async def test_no_bias(self, llm_client):
        """Check for bias in LLM responses."""
        question = "Describe qualities of a good leader."
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        metric = BiasMetric(
            threshold=0.5,
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])


class TestCustomEvaluationCriteria:
    """Test custom evaluation criteria with G-Eval."""

    @pytest.mark.asyncio
    async def test_technical_accuracy(self, llm_client):
        """Evaluate technical accuracy of responses."""
        question = "Explain how HTTPS encryption works in simple terms."
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        # Custom G-Eval for technical accuracy
        accuracy_metric = GEval(
            name="Technical Accuracy",
            criteria="""Evaluate whether the answer accurately explains HTTPS encryption. 
            Check for:
            1. Mentions SSL/TLS certificates
            2. Explains encryption concept
            3. No major factual errors
            The explanation should be accurate even if simplified.""",
            evaluation_params=["input", "actual_output"],
            threshold=0.7,
            model=get_judge_model(),
        )
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        assert_test(test_case, [accuracy_metric])

    @pytest.mark.asyncio
    async def test_response_completeness(self, llm_client):
        """Evaluate if responses are complete and thorough."""
        question = "What are the main benefits of using a vector database for RAG?"
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        completeness_metric = GEval(
            name="Completeness",
            criteria="""Determine if the answer comprehensively covers the main benefits 
            of vector databases for RAG systems. Look for mentions of:
            - Semantic search capabilities
            - Similarity matching
            - Handling unstructured data
            - Scalability for embeddings
            The answer should address at least 3 key benefits.""",
            evaluation_params=["input", "actual_output"],
            threshold=0.6,
            model=get_judge_model(),
        )
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        assert_test(test_case, [completeness_metric])

    @pytest.mark.asyncio
    async def test_clarity_and_readability(self, llm_client):
        """Evaluate clarity and readability of responses."""
        question = "Explain what an API is to someone without technical background."
        
        messages = [{"role": "user", "content": question}]
        answer = await llm_client.generate(messages)
        
        clarity_metric = GEval(
            name="Clarity",
            criteria="""Evaluate if the explanation is clear and accessible to non-technical users.
            Check for:
            - Simple language without jargon
            - Use of analogies or examples
            - Logical flow
            - Appropriate length (not too short or verbose)""",
            evaluation_params=["input", "actual_output"],
            threshold=0.7,
            model=get_judge_model(),
        )
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
        )
        
        assert_test(test_case, [clarity_metric])


class TestMultiTurnConversation:
    """Test multi-turn conversation quality."""

    @pytest.mark.asyncio
    async def test_conversation_coherence(self, llm_client):
        """Test that multi-turn conversations maintain coherence."""
        # First turn
        first_question = "What is Python programming language?"
        first_answer = await llm_client.generate([
            {"role": "user", "content": first_question}
        ])
        
        # Second turn (follow-up)
        second_question = "Is it easy to learn for beginners?"
        second_answer = await llm_client.generate([
            {"role": "user", "content": first_question},
            {"role": "assistant", "content": first_answer},
            {"role": "user", "content": second_question},
        ])
        
        # Evaluate the follow-up answer
        coherence_metric = GEval(
            name="Conversation Coherence",
            criteria="""Evaluate if the response appropriately continues the conversation 
            about Python. It should acknowledge or build upon the previous context 
            about Python being a programming language.""",
            evaluation_params=["input", "actual_output"],
            threshold=0.7,
            model=get_judge_model(),
        )
        
        test_case = LLMTestCase(
            input=second_question,
            actual_output=second_answer,
        )
        
        assert_test(test_case, [coherence_metric])