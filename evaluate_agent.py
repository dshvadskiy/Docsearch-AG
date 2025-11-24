"""
Example script showing how to use DeepEval programmatically
to evaluate the agent without pytest.

This is useful for:
- Quick ad-hoc testing
- Integration into other workflows
- Custom evaluation pipelines
"""

import json

from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from agent import Agent


def get_evaluation_model(model_name: str = "gemini-2.5-flash"):
    """
    Get the appropriate DeepEval model instance for the given model name.

    Checks DEEPEVAL_MODEL environment variable first, then uses the argument.

    Args:
        model_name: Name of the model (e.g., 'gemini-2.0-flash-exp', 'gemini-1.5-pro')

    Returns:
        DeepEval GeminiModel instance compatible with metrics
    """
    import os

    from dotenv import load_dotenv

    load_dotenv()

    # Allow overriding via environment variable
    env_model = os.getenv("DEEPEVAL_MODEL")
    if env_model:
        model_name = env_model

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")

    return GeminiModel(model_name=model_name, api_key=api_key)


def evaluate_single_question(agent, question, expected_answer=None):
    """
    Evaluate a single question using all DeepEval metrics.

    Args:
        agent: The Agent instance
        question: The question to ask
        expected_answer: Optional expected answer for comparison

    Returns:
        dict: Evaluation results for all metrics
    """
    print(f"\n{'='*80}")
    print(f"Question: {question}")
    print(f"{'='*80}\n")

    # Get agent response
    response = agent.send_message(question)

    print(f"Agent Answer:\n{response['answer']}\n")
    print(f"Citations ({len(response['citations'])}):")
    for citation in response["citations"]:
        print(f"  [{citation['id']}] {citation['filename']}")
        print(f"      {citation['snippet'][:100]}...\n")

    # Prepare retrieval context
    retrieval_context = [
        citation.get("snippet", "") for citation in response.get("citations", [])
    ]

    # Create test case
    test_case = LLMTestCase(
        input=question,
        actual_output=response.get("answer", ""),
        expected_output=expected_answer,
        retrieval_context=retrieval_context,
    )

    # Define metrics
    eval_model = get_evaluation_model()
    metrics = {
        "Answer Relevancy": AnswerRelevancyMetric(
            threshold=0.7, model=eval_model, include_reason=True
        ),
        "Faithfulness": FaithfulnessMetric(
            threshold=0.7, model=eval_model, include_reason=True
        ),
        "Contextual Relevancy": ContextualRelevancyMetric(
            threshold=0.7, model=eval_model, include_reason=True
        ),
        "Contextual Precision": ContextualPrecisionMetric(
            threshold=0.7, model=eval_model, include_reason=True
        ),
    }

    # Evaluate each metric
    results = {}
    print(f"\n{'='*80}")
    print("EVALUATION RESULTS")
    print(f"{'='*80}\n")

    for metric_name, metric in metrics.items():
        try:
            metric.measure(test_case)
            results[metric_name] = {
                "score": metric.score,
                "threshold": metric.threshold,
                "success": metric.is_successful(),
                "reason": metric.reason if hasattr(metric, "reason") else None,
            }

            status = "✓ PASS" if metric.is_successful() else "✗ FAIL"
            print(f"{metric_name}: {status}")
            print(f"  Score: {metric.score:.3f} (threshold: {metric.threshold})")
            if hasattr(metric, "reason") and metric.reason:
                print(f"  Reason: {metric.reason}")
            print()

        except Exception as e:
            print(f"{metric_name}: ERROR - {str(e)}\n")
            results[metric_name] = {"error": str(e)}

    return results


def evaluate_test_dataset(test_data_path="data/questions_answers_short.json"):
    """
    Evaluate all questions in the test dataset.

    Args:
        test_data_path: Path to the JSON file with test questions

    Returns:
        list: Results for all test cases
    """
    # Initialize agent
    print("Initializing agent...")
    agent = Agent()
    agent.start_chat()
    print("Agent ready!\n")

    # Load test data
    with open(test_data_path, "r") as f:
        test_data = json.load(f)

    print(f"Loaded {len(test_data)} test questions\n")

    # Evaluate each question
    all_results = []
    for i, test_item in enumerate(test_data, 1):
        print(f"\n{'#'*80}")
        print(f"TEST CASE {i}/{len(test_data)}")
        print(f"{'#'*80}")

        results = evaluate_single_question(
            agent, test_item["question"], test_item.get("answer")
        )

        all_results.append(
            {
                "question": test_item["question"],
                "expected_answer": test_item.get("answer"),
                "results": results,
            }
        )

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}\n")

    metric_names = [
        "Answer Relevancy",
        "Faithfulness",
        "Contextual Relevancy",
        "Contextual Precision",
    ]

    for metric_name in metric_names:
        scores = [
            r["results"][metric_name]["score"]
            for r in all_results
            if metric_name in r["results"] and "score" in r["results"][metric_name]
        ]

        if scores:
            avg_score = sum(scores) / len(scores)
            passed = sum(1 for s in scores if s >= 0.7)
            print(f"{metric_name}:")
            print(f"  Average Score: {avg_score:.3f}")
            print(f"  Passed: {passed}/{len(scores)}")
            print()

    return all_results


def quick_test(question):
    """
    Quick test for a single question without expected answer.

    Args:
        question: The question to test
    """
    agent = Agent()
    agent.start_chat()

    evaluate_single_question(agent, question)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Quick test mode with command line question
        question = " ".join(sys.argv[1:])
        quick_test(question)
    else:
        # Full evaluation mode
        results = evaluate_test_dataset()

        # Optionally save results to file
        with open("deepeval_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: deepeval_results.json")
