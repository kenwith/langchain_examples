"""Example: Custom evaluator for a simple accuracy metric.

This script demonstrates how to define a custom evaluator that computes a
simple accuracy metric by comparing the model's prediction to a reference
answer, and how to include that evaluator in an evaluation run using
LangChain's evaluation framework.

It also includes standalone helper functions:

- ``compute_accuracy``: Computes accuracy from a list of predictions and
  ground truth labels.
- ``evaluate_response``: Scores a single prediction against a reference
  answer and returns a dictionary with the score and an optional comment.
- ``evaluate_answers``: Scores each prediction/reference pair and prints a
  summary table with per-item scores and overall accuracy.
- ``run_evaluation``: Runs the evaluation using the configured evaluator.
- ``print_evaluation_summary``: Formats and prints a summary of the scorer
  results returned by the evaluation run.
- ``format_results``: Prints detailed evaluation results, including each
  evaluator's description, score, and any comments, and then calls
  ``print_evaluation_summary`` to display a final summary.

Metrics
-------
The evaluation run uses the following metric:

- **Accuracy**: Computed by ``AccuracyEvaluator``. The score is 1.0 if the
  prediction matches the reference answer exactly after stripping surrounding
  whitespace and converting to lowercase, and 0.0 otherwise. The result is a
  dictionary with a ``score`` key and an optional ``comment`` key.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

from langchain.evaluation.schema import StringEvaluator
from langchain.smith import RunEvalConfig
from langsmith.evaluation import evaluate


def compute_accuracy(
    predictions: Sequence[str],
    ground_truth: Sequence[str],
) -> float:
    """Compute the accuracy of predictions against ground truth labels.

    Each prediction is matched to the corresponding ground truth label after
    removing surrounding whitespace and converting to lowercase. The accuracy
    is the fraction of matching pairs.

    Args:
        predictions: A sequence of model predictions.
        ground_truth: A sequence of ground truth labels.

    Returns:
        The proportion of predictions that match their ground truth label.

    Raises:
        ValueError: If ``predictions`` and ``ground_truth`` have different
            lengths.
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(
            "Predictions and ground truth must have the same length."
        )

    if len(predictions) == 0:
        return 0.0

    matches = sum(
        1
        for prediction, expected in zip(predictions, ground_truth)
        if prediction.strip().lower() == expected.strip().lower()
    )
    return matches / len(predictions)


def evaluate_response(
    prediction: str,
    reference: Optional[str] = None,
) -> dict:
    """Score a single prediction against a reference answer.

    The evaluation criteria are identical to :func:`compute_accuracy`: the
    prediction is considered correct if it matches the reference answer exactly
    after stripping surrounding whitespace and converting to lowercase. The
    returned dictionary contains a ``"score"`` key with a float value of 1.0
    for a match and 0.0 otherwise. If no reference is provided, the score is
    0.0 and the dictionary also contains a ``"comment"`` key explaining that no
    reference answer was supplied.

    Args:
        prediction: The model's generated response.
        reference: The reference answer.

    Returns:
        A dictionary with the score and an optional comment. The ``"score"``
        value is a float in ``{0.0, 1.0}``. The ``"comment"`` key is present
        only when the score cannot be computed normally.
    """
    if reference is None:
        return {
            "score": 0.0,
            "comment": "No reference answer provided.",
        }

    score = compute_accuracy([prediction], [reference])
    return {"score": score}


def evaluate_answers(
    predictions: Sequence[str],
    ground_truth: Sequence[str],
) -> None:
    """Score each prediction against its reference answer and print a summary table.

    This helper computes a score for each prediction/reference pair using
    :func:`evaluate_response`, prints a row for each pair showing the index,
    prediction, reference, score, and pass/fail status, and then prints the
    overall accuracy computed by :func:`compute_accuracy`.

    Args:
        predictions: A sequence of model predictions.
        ground_truth: A sequence of ground truth labels.

    Raises:
        ValueError: If ``predictions`` and ``ground_truth`` have different
            lengths.
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(
            "Predictions and ground truth must have the same length."
        )

    print("\nAnswer Evaluation")
    print("-----------------")
    header = f"{'#':<4}{'Prediction':<30}{'Reference':<30}{'Score':<7}Status"
    print(header)
    print("-" * len(header))

    for i, (prediction, reference) in enumerate(
        zip(predictions, ground_truth), start=1
    ):
        result = evaluate_response(prediction, reference)
        score = result["score"]
        status = "pass" if score >= 0.5 else "fail"
        print(
            f"{i:<4}{prediction:<30}{reference:<30}{score:<7.2f}{status}"
        )

    print("-" * len(header))
    accuracy = compute_accuracy(predictions, ground_truth)
    print(f"Overall accuracy: {accuracy:.2f}")


class AccuracyEvaluator(StringEvaluator):
    """Evaluator that computes a simple accuracy metric.

    The evaluator compares the prediction to a reference answer and returns
    a score of 1.0 if they match exactly (after stripping whitespace and
    ignoring case) and 0.0 otherwise.
    """

    @property
    def evaluation_name(self) -> str:
        """Return the name of the evaluator."""
        return "accuracy"

    def _evaluate_strings(
        self,
        prediction: str,
        reference: Optional[str] = None,
        input: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Evaluate the accuracy of the prediction against the reference.

        Args:
            prediction: The model's generated response.
            reference: The reference answer.
            input: The original input (optional).
            **kwargs: Additional keyword arguments.

        Returns:
            A dictionary with the score and a comment if no reference is provided.
        """
        return evaluate_response(prediction, reference)


def build_evaluator() -> RunEvalConfig:
    """Build the evaluation configuration.

    This helper creates a custom accuracy evaluator and returns a
    ``RunEvalConfig`` that includes it in the evaluation run.

    Returns:
        A ``RunEvalConfig`` containing the custom accuracy evaluator.
    """
    return RunEvalConfig(evaluators=[AccuracyEvaluator()])


def run_evaluation(dataset_name: str = "my_dataset") -> "EvaluationResults":
    """Run the evaluation using the configured evaluator.

    The evaluation uses the ``AccuracyEvaluator`` defined in this module to
    score model outputs against reference answers from the dataset. The
    results are returned as an ``EvaluationResults`` object.

    This function requires the ``LANGCHAIN_API_KEY`` environment variable to
    be set. If it is missing, a ``RuntimeError`` is raised with a clear
    message.

    Args:
        dataset_name: The name of the dataset to evaluate. Defaults to
            ``"my_dataset"``.

    Returns:
        The evaluation results object containing per-example scores.

    Raises:
        RuntimeError: If the LangSmith API key is missing or authentication
            fails.
    """
    eval_config = build_evaluator()

    api_key = os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing LangSmith API key. Please set the LANGCHAIN_API_KEY "
            "environment variable to run evaluations."
        )

    try:
        results = evaluate(
            dataset_name,
            evaluators=eval_config,
        )
    except Exception as exc:
        error_message = str(exc).lower()
        if (
            "api key" in error_message
            or "unauthorized" in error_message
            or "authentication" in error_message
        ):
            raise RuntimeError(
                "Failed to authenticate with LangSmith. Please check that "
                "LANGCHAIN_API_KEY is set correctly and has access to the "
                "dataset."
            ) from exc
        raise

    return results


def _evaluator_description(key: str) -> str:
    """Return a human-readable description for a given evaluator key."""
    descriptions = {
        "accuracy": "Checks whether the prediction exactly matches the reference answer.",
    }
    return descriptions.get(key, "No description available.")


def print_evaluation_summary(evaluation_results: Sequence) -> None:
    """Print a formatted summary of scorer results.

    The summary lists each evaluator's key, score, and pass/fail status, and
    ends with a total count of passed and failed evaluators. Scores of 1.0
    are considered passes, scores of 0.0 are considered failures, and scores
    between 0.0 and 1.0 are considered passes if they are greater than or
    equal to 0.5.

    Args:
        evaluation_results: A sequence of evaluation result objects, each
            containing ``key`` and ``score`` attributes.
    """
    total = len(evaluation_results)
    passed = 0
    failed = 0

    print("\nEvaluation Summary")
    print("------------------")
    for res in evaluation_results:
        score = res.score
        if score == 1.0:
            status = "pass"
            passed += 1
        elif score == 0.0:
            status = "fail"
            failed += 1
        else:
            status = "pass" if score >= 0.5 else "fail"
            if status == "pass":
                passed += 1
            else:
                failed += 1
        print(f"  {res.key}: {score:.2f} ({status})")

    print("------------------")
    print(f"Total: {total} evaluator(s), {passed} passed, {failed} failed.")


def format_results(results) -> None:
    """Print evaluation results in a readable format with clear metric names.

    This function prints a detailed breakdown of each evaluator's description,
    score, and comment, and then calls ``print_evaluation_summary`` to display
    a final summary.
    """
    print("Evaluation Results")
    print("------------------")

    for res in results.results:
        evaluator_name = res.key
        score = res.score

        # Print a clear header for each evaluator.
        print(f"\nEvaluator: {evaluator_name}")
        print(f"  Description: {_evaluator_description(evaluator_name)}")

        # Print the score with an explanation.
        if score == 1.0:
            print(f"  Score: 1.0 (pass)")
        elif score == 0.0:
            print(f"  Score: 0.0 (fail)")
        else:
            print(f"  Score: {score:.2f}")

        comment = getattr(res, "comment", None)
        if comment:
            print(f"  Comment: {comment}")

    print_evaluation_summary(results.results)


def main() -> None:
    """Run the evaluation and display the results."""
    try:
        results = run_evaluation()
        format_results(results)
    except RuntimeError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
