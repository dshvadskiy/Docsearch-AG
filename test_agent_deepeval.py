"""
DeepEval test suite for the Agent class.

This test suite evaluates the agent's performance on question-answering tasks
using the DeepEval framework with various metrics including:
- Answer Relevancy
- Faithfulness (hallucination detection)
- Contextual Relevancy
- Contextual Precision

NOTE: This test suite expects pre-generated responses in a JSON file.
Run `python generate_agent_responses.py` first.
"""

import json
import os

import pytest
from deepeval import assert_test
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase


def get_evaluation_model(model_name: str = "gemini-2.5-flash"):
    """
    Get the appropriate DeepEval model instance for the given model name.

    Checks DEEPEVAL_MODEL environment variable first, then uses the argument.

    Args:
        model_name: Name of the model (e.g., 'gemini-2.0-flash-exp', 'gemini-1.5-pro')

    Returns:
        DeepEval GeminiModel instance compatible with metrics
    """
    # Allow overriding via environment variable (useful for pytest)
    env_model = os.getenv("DEEPEVAL_MODEL")
    if env_model:
        model_name = env_model

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        # Try loading dotenv if not set (e.g. running pytest directly)
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")

    return GeminiModel(model_name=model_name, api_key=api_key)


class TestAgentWithDeepEval:
    """Test suite for Agent using DeepEval framework and pre-generated responses."""

    @classmethod
    def setup_class(cls):
        """Load pre-generated responses once for all tests."""
        responses_file = os.getenv("DEEPEVAL_RESPONSES_FILE", "eval_results/responses.json")
        
        if not os.path.exists(responses_file):
            raise FileNotFoundError(
                f"Responses file not found: {responses_file}. "
                "Please run 'python generate_agent_responses.py' first."
            )

        with open(responses_file, "r") as f:
            cls.responses = json.load(f)
            
        # Create a map for easier lookup if needed, or just access by index
        # Assuming the order matches the test data, but let's be safe and map by question
        cls.response_map = {r["question"]: r for r in cls.responses}
        
        # Also load the original test data to ensure we have the expected answers
        # (Though they are also in the responses file, it's good to be consistent)
        cls.test_data = cls.responses # The responses file contains everything we need

    def _create_test_case(self, response_item: dict) -> LLMTestCase:
        """
        Create a DeepEval test case from a response item.

        Args:
            response_item: Dictionary containing question, expected_answer, actual_answer, citations

        Returns:
            LLMTestCase configured for evaluation
        """
        # Extract retrieval context from citations
        retrieval_context = [
            citation.get("snippet", "")
            for citation in response_item.get("citations", [])
        ]

        return LLMTestCase(
            input=response_item["question"],
            actual_output=response_item.get("actual_answer", ""),
            expected_output=response_item.get("expected_answer"),
            retrieval_context=retrieval_context,
        )

    @pytest.mark.parametrize("test_index", [0, 1])
    def test_answer_relevancy(self, test_index):
        """Test that answers are relevant to the questions asked."""
        response_item = self.responses[test_index]
        test_case = self._create_test_case(response_item)

        # Define metric
        metric = AnswerRelevancyMetric(
            threshold=0.7,
            model=get_evaluation_model(),
            include_reason=True,
        )

        # Assert test
        assert_test(test_case, [metric])

    @pytest.mark.parametrize("test_index", [0, 1])
    def test_faithfulness(self, test_index):
        """Test that answers are faithful to the retrieved context (no hallucinations)."""
        response_item = self.responses[test_index]
        test_case = self._create_test_case(response_item)

        # Define metric
        metric = FaithfulnessMetric(
            threshold=0.7, model=get_evaluation_model(), include_reason=True
        )

        # Assert test
        assert_test(test_case, [metric])

    @pytest.mark.parametrize("test_index", [0, 1])
    def test_contextual_relevancy(self, test_index):
        """Test that retrieved context is relevant to the question."""
        response_item = self.responses[test_index]
        test_case = self._create_test_case(response_item)

        # Define metric
        metric = ContextualRelevancyMetric(
            threshold=0.7, model=get_evaluation_model(), include_reason=True
        )

        # Assert test
        assert_test(test_case, [metric])

    @pytest.mark.parametrize("test_index", [0, 1])
    def test_contextual_precision(self, test_index):
        """Test the precision of retrieved context."""
        response_item = self.responses[test_index]
        test_case = self._create_test_case(response_item)

        # Define metric
        metric = ContextualPrecisionMetric(
            threshold=0.7, model=get_evaluation_model(), include_reason=True
        )

        # Assert test
        assert_test(test_case, [metric])

    @pytest.mark.parametrize("test_index", [0, 1])
    def test_all_metrics_combined(self, test_index):
        """Test all metrics together for comprehensive evaluation."""
        response_item = self.responses[test_index]
        test_case = self._create_test_case(response_item)

        # Define all metrics
        eval_model = get_evaluation_model()
        metrics = [
            AnswerRelevancyMetric(threshold=0.7, model=eval_model, include_reason=True),
            FaithfulnessMetric(threshold=0.7, model=eval_model, include_reason=True),
            ContextualRelevancyMetric(
                threshold=0.7, model=eval_model, include_reason=True
            ),
            ContextualPrecisionMetric(
                threshold=0.7, model=eval_model, include_reason=True
            ),
        ]

        # Assert test with all metrics
        assert_test(test_case, metrics)


def test_agent_response_format():
    """Test that agent returns properly formatted responses (using cached data)."""
    # Load responses manually since this is a standalone function
    responses_file = os.getenv("DEEPEVAL_RESPONSES_FILE", "eval_results/responses.json")
    if not os.path.exists(responses_file):
        pytest.skip("Responses file not found")
        
    with open(responses_file, "r") as f:
        responses = json.load(f)
        
    # Test the first response as a sample
    if not responses:
        pytest.skip("No responses found in file")
        
    response_item = responses[0]
    
    # Check structure
    assert "actual_answer" in response_item, "Response must contain 'actual_answer'"
    assert "citations" in response_item, "Response must contain 'citations'"
    assert isinstance(response_item["actual_answer"], str), "Answer must be a string"
    assert isinstance(response_item["citations"], list), "Citations must be a list"

    # Check citation structure
    for citation in response_item["citations"]:
        assert "id" in citation, "Citation must have 'id' field"
        assert "filename" in citation, "Citation must have 'filename' field"
        assert "snippet" in citation, "Citation must have 'snippet' field"
        assert isinstance(citation["id"], int), "Citation ID must be an integer"
        assert isinstance(
            citation["filename"], str
        ), "Citation filename must be a string"
        assert isinstance(citation["snippet"], str), "Citation snippet must be a string"


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
