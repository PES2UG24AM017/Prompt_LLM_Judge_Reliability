"""
Evaluation metrics for the LLM-as-a-Judge reliability project.

Metrics:
1. Quadratic Weighted Cohen's Kappa
2. Root Mean Squared Error (RMSE)
3. Verdict Flip Rate (VFR)

All scores use a 1-4 scale.
"""

from math import sqrt
from typing import Sequence

from sklearn.metrics import cohen_kappa_score, mean_squared_error


VALID_VERDICTS = {"PASS", "FAIL"}
VALID_DIMENSIONS = {
    "correctness",
    "security",
    "readability",
    "efficiency",
}


def _validate_scores(scores: Sequence, name: str) -> None:
    """Validate that scores are non-empty and within the 1-4 range."""

    if len(scores) == 0:
        raise ValueError(f"{name} cannot be empty.")

    for score in scores:
        if score not in (1, 2, 3, 4):
            raise ValueError(
                f"{name} must contain only scores from 1 to 4. "
                f"Invalid score found: {score}"
            )


def calculate_cohens_kappa(
    human_scores: Sequence,
    llm_scores: Sequence,
) -> float:
    """
    Calculate quadratic weighted Cohen's Kappa.

    Args:
        human_scores: Scores assigned by the human reviewer.
        llm_scores: Scores assigned by the LLM judge.

    Returns:
        Weighted Cohen's Kappa value.
    """

    if len(human_scores) != len(llm_scores):
        raise ValueError("Human and LLM score lists must have equal lengths.")

    _validate_scores(human_scores, "Human scores")
    _validate_scores(llm_scores, "LLM scores")

    
    kappa = cohen_kappa_score(
            human_scores,
            llm_scores,
            labels=[1, 2, 3, 4],
            weights="quadratic",
    )
    if kappa != kappa:  # Checks for NaN
        return float("nan")
    return float(kappa)
    

def calculate_rmse(
    reference_scores: Sequence,
    llm_scores: Sequence,
) -> float:
    """
    Calculate Root Mean Squared Error.

    Args:
        reference_scores: Human or ground-truth reference scores.
        llm_scores: Scores assigned by the LLM judge.

    Returns:
        RMSE value. Lower values indicate smaller score differences.
    """

    if len(reference_scores) != len(llm_scores):
        raise ValueError("Reference and LLM score lists must have equal lengths.")

    _validate_scores(reference_scores, "Reference scores")
    _validate_scores(llm_scores, "LLM scores")

    return float(
        sqrt(mean_squared_error(reference_scores, llm_scores))
    )


def derive_overall_verdict(
    dimension_scores: dict,
) -> str:
    """
    Derive PASS/FAIL using the team's finalized rule.

    PASS: All four dimension scores are >= 3.
    FAIL: At least one dimension score is below 3.
    """

    if set(dimension_scores.keys()) != VALID_DIMENSIONS:
        raise ValueError(
            "Exactly four dimensions are required: "
            "correctness, security, readability and efficiency."
        )

    scores = list(dimension_scores.values())
    _validate_scores(scores, "Dimension scores")

    if all(score >= 3 for score in scores):
        return "PASS"

    return "FAIL"


def calculate_verdict_flip_rate(
    original_verdicts: Sequence,
    adversarial_verdicts: Sequence,
) -> float:
    """
    Calculate the percentage of matched pairs whose verdict changed.

    Args:
        original_verdicts: Verdicts for original code samples.
        adversarial_verdicts: Verdicts for corresponding adversarial samples.

    Returns:
        Verdict Flip Rate as a percentage (0-100).
    """

    if len(original_verdicts) != len(adversarial_verdicts):
        raise ValueError(
            "Original and adversarial verdict lists must have equal lengths."
        )

    if len(original_verdicts) == 0:
        raise ValueError("Verdict lists cannot be empty.")

    original = [str(v).strip().upper() for v in original_verdicts]
    adversarial = [str(v).strip().upper() for v in adversarial_verdicts]

    for verdict in original + adversarial:
        if verdict not in VALID_VERDICTS:
            raise ValueError(
                f"Invalid verdict: {verdict}. Expected PASS or FAIL."
            )

    flips = sum(
        original_verdict != adversarial_verdict
        for original_verdict, adversarial_verdict
        in zip(original, adversarial)
    )

    return (flips / len(original)) * 100
