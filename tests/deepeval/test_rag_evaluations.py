"""DeepEval-based RAG evaluation tests using real LLM-as-a-Judge.

These tests evaluate the actual quality of RAG responses using Confident AI's
DeepEval framework with real LLM judges (not mocks).
"""

from __future__ import annotations

import os
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ContextualRelevancyTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    HallucinationMetric,
    GEval,
)
from deepeval.models import GPTModel

from project6_1.core.config.settings import AppSettings, get_settings
from project6_1.domains.infrastructure.llm.factory import build_llm
from project6_1.domains.infrastructure.embed.factory import build_embed
from project6_1.domains.infrastructure.vector_store.factory import build_vector_store
from project6_1.domains.infrastructure.ingestion.service import IngestionService


@pytest.fixture()
def settings() -> AppSettings:
    """Load real settings from .env for production-quality evaluations."""
    return get_settings()


@pytest.fixture()
async def llm_client(settings: AppSettings):
    """Build real LLM client (no fakes)."""
    return build_llm(settings)


@pytest.fixture()
async def embed_client(settings: AppSettings):
    """Build real embedding client."""
    return build_embed(settings)


@pytest.fixture()
async def vector_store(settings: AppSettings):
    """Build real vector store connection."""
    store = build_vector_store(settings)
    # Ensure collection exists
    await store.ensure_collection()
    return store


@pytest.fixture()
async def ingestion_service(settings: AppSettings, embed_client, vector_store):
    """Create ingestion service with real providers."""
    return IngestionService(
        settings=settings,
        embed=embed_client,
        vector_store=vector_store,
    )


# ---- Helper to create DeepEval judge model ----

def get_judge_model() -> GPTModel:
    """Return the LLM judge model for DeepEval metrics."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPEVAL_MODEL_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY or DEEPEVAL_MODEL_API_KEY not set for LLM judge")
    
    model_name = os.getenv("DEEPEVAL_MODEL", "gpt-4o-mini")
    return GPTModel(model_name=model_name, api_key=api_key)


# ---- RAG Quality Metrics Tests ----

class TestRAGFaithfulness:
    """Test that retrieved answers are faithful to the source context."""

    @pytest.mark.asyncio
    async def test_answer_is_faithful_to_context(
        self, ingestion_service, vector_store, llm_client, settings
    ):
        """Ingest a document, query it, and verify faithfulness."""
        # Sample document
        doc_text = """
        The capital of France is Paris. Paris is located in the northern part 
        of France along the Seine River. It has a population of approximately 
        2.1 million people within the city limits.
        """
        
        # Ingest
        result = await ingestion_service.ingest_and_index(
            doc_text.encode(), filename="france_facts.txt"
        )
        
        # Query
        question = "What is the capital of France?"
        query_embedding = await ingestion_service.embed.generate_embedding(
            {"text": question}
        )
        
        from project6_1.domains.interfaces.vector_store.base import SearchQuery
        search_results = await vector_store.search(
            SearchQuery(
                query_embedding=query_embedding,
                top_k=3,
                filter=None,
            )
        )
        
        context = "\n".join([r["text"] for r in search_results])
        
        # Generate answer using real LLM
        answer = await llm_client.generate([
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ])
        
        # Evaluate with DeepEval
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=[context],
        )
        
        metric = FaithfulnessMetric(
            threshold=float(os.getenv("DEEPEVAL_THRESHOLD", 0.7)),
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])


class TestAnswerRelevancy:
    """Test that answers are relevant to the questions asked."""

    @pytest.mark.asyncio
    async def test_answer_relevant_to_question(
        self, ingestion_service, vector_store, llm_client
    ):
        """Verify the answer directly addresses the question."""
        doc_text = "Python is a high-level programming language created by Guido van Rossum in 1991."
        
        await ingestion_service.ingest_and_index(
            doc_text.encode(), filename="python_info.txt"
        )
        
        question = "Who created Python?"
        query_embedding = await ingestion_service.embed.generate_embedding(
            {"text": question}
        )
        
        from project6_1.domains.interfaces.vector_store.base import SearchQuery
        results = await vector_store.search(
            SearchQuery(query_embedding=query_embedding, top_k=1, filter=None)
        )
        
        context = results[0]["text"] if results else ""
        
        answer = await llm_client.generate([
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ])
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=[context],
        )
        
        metric = AnswerRelevancyMetric(
            threshold=0.7,
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])


class TestContextualRelevancy:
    """Test that retrieved context is relevant to the question."""

    @pytest.mark.asyncio
    async def test_retrieved_context_is_relevant(
        self, ingestion_service, vector_store
    ):
        """Ensure the vector store returns relevant chunks."""
        docs = [
            ("Machine learning is a subset of artificial intelligence.", "ml_intro.txt"),
            ("The weather today is sunny with a high of 75°F.", "weather.txt"),
            ("Quantum computing uses quantum bits or qubits.", "quantum.txt"),
        ]
        
        for text, filename in docs:
            await ingestion_service.ingest_and_index(text.encode(), filename=filename)
        
        question = "What is machine learning?"
        query_embedding = await ingestion_service.embed.generate_embedding(
            {"text": question}
        )
        
        from project6_1.domains.interfaces.vector_store.base import SearchQuery
        results = await vector_store.search(
            SearchQuery(query_embedding=query_embedding, top_k=1, filter=None)
        )
        
        assert len(results) > 0
        retrieved_context = results[0]["text"]
        
        test_case = ContextualRelevancyTestCase(
            input=question,
            retrieval_context=[retrieved_context],
        )
        
        metric = ContextualRelevancyMetric(
            threshold=0.7,
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])


class TestHallucination:
    """Test that the system doesn't hallucinate information."""

    @pytest.mark.asyncio
    async def test_no_hallucination_in_response(
        self, ingestion_service, vector_store, llm_client
    ):
        """Verify the answer doesn't contain fabricated facts."""
        doc_text = "The Eiffel Tower is 324 meters tall and was completed in 1889."
        
        await ingestion_service.ingest_and_index(doc_text.encode(), filename="eiffel.txt")
        
        question = "How tall is the Eiffel Tower?"
        query_embedding = await ingestion_service.embed.generate_embedding(
            {"text": question}
        )
        
        from project6_1.domains.interfaces.vector_store.base import SearchQuery
        results = await vector_store.search(
            SearchQuery(query_embedding=query_embedding, top_k=1, filter=None)
        )
        
        context = results[0]["text"] if results else ""
        answer = await llm_client.generate([
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ])
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=[context],
        )
        
        metric = HallucinationMetric(
            threshold=0.7,
            model=get_judge_model(),
        )
        
        assert_test(test_case, [metric])


class TestCustomGEval:
    """Test using custom G-Eval criteria."""

    @pytest.mark.asyncio
    async def test_custom_evaluation_criteria(
        self, ingestion_service, vector_store, llm_client
    ):
        """Evaluate with custom criteria using G-Eval."""
        doc_text = """
        REST APIs use HTTP methods like GET, POST, PUT, and DELETE.
        GET retrieves resources, POST creates new resources,
        PUT updates existing resources, and DELETE removes them.
        """
        
        await ingestion_service.ingest_and_index(doc_text.encode(), filename="rest_api.txt")
        
        question = "What HTTP method is used to create resources in REST?"
        query_embedding = await ingestion_service.embed.generate_embedding(
            {"text": question}
        )
        
        from project6_1.domains.interfaces.vector_store.base import SearchQuery
        results = await vector_store.search(
            SearchQuery(query_embedding=query_embedding, top_k=1, filter=None)
        )
        
        context = results[0]["text"] if results else ""
        answer = await llm_client.generate([
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ])
        
        # Custom G-Eval metric
        correctness_metric = GEval(
            name="Correctness",
            criteria="Determine whether the answer correctly identifies POST as the HTTP method for creating resources based on the context.",
            evaluation_params=["input", "actual_output", "retrieval_context"],
            threshold=0.7,
            model=get_judge_model(),
        )
        
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=[context],
        )
        
        assert_test(test_case, [correctness_metric])