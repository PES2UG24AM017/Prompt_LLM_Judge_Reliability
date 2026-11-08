
"""
Agreement analysis for the LLM-as-a-Judge reliability project.

Track 1: Human-LLM agreement
    - Readability
    - Efficiency

Track 2: LLM-Ground Truth evaluation
    - Correctness
    - Security
    - Readability
    - Efficiency

Metrics:
    - Quadratic Weighted Cohen's Kappa
    - Root Mean Squared Error (RMSE)
"""

from pathlib import Path

import pandas as pd

from src.evaluation.metrics import (
    calculate_cohens_kappa,
    calculate_rmse,
)


DIMENSIONS = [
    "correctness",
    "security",
    "readability",
    "efficiency",
]

HUMAN_DIMENSIONS = [
    "readability",
    "efficiency",
]


def _validate_columns(data: pd.DataFrame, required: set, name: str):
    """Validate required columns."""

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )


def _successful_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep successful prediction records only."""

    data = predictions.copy()

    data["status"] = (
        data["status"].astype(str).str.strip().str.lower()
    )

    return data[data["status"] == "success"].copy()


def _validate_reference_data(data: pd.DataFrame, name: str):
    """Ensure reference sample IDs are unique."""

    if data["sample_id"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate sample_id values."
        )


def _calculate_metrics(
    reference_scores,
    llm_scores,
    judge_name,
    prompt_strategy,
    dimension,
    reference_type,
    run_count,
):
    """Calculate agreement metrics for one judge and dimension."""

    return {
        "judge_name": judge_name,
        "prompt_strategy": prompt_strategy,
        "dimension": dimension,
        "reference_type": reference_type,
        "sample_count": len(reference_scores),
        "run_count": run_count,
        "cohens_kappa": calculate_cohens_kappa(
            reference_scores,
            llm_scores,
        ),
        "rmse": calculate_rmse(
            reference_scores,
            llm_scores,
        ),
    }


def _evaluate_agreement(
    predictions: pd.DataFrame,
    reference_data: pd.DataFrame,
    dimensions: list,
    reference_type: str,
) -> pd.DataFrame:
    """Shared evaluation logic for both agreement tracks."""

    data = _successful_predictions(predictions)

    if data.empty:
        return pd.DataFrame()

    merged = data.merge(
        reference_data,
        on="sample_id",
        how="inner",
        validate="many_to_one",
    )

    if merged.empty:
        return pd.DataFrame()

    results = []

    for (judge, strategy), group in merged.groupby(
        ["judge_name", "prompt_strategy"]
    ):
        for dimension in dimensions:

            reference_column = f"{dimension}_reference"
            llm_column = f"{dimension}_score"

            reference = pd.to_numeric(
                group[reference_column],
                errors="coerce",
            )

            llm = pd.to_numeric(
                group[llm_column],
                errors="coerce",
            )

            # Exclude records where either score is missing.
            valid = reference.notna() & llm.notna()

            reference = reference[valid]
            llm = llm[valid]

            if reference.empty:
                continue

            # Scores must be integers from 1 to 4.
            valid_scores = (
                reference.isin([1, 2, 3, 4])
                & llm.isin([1, 2, 3, 4])
            )

            reference = reference[valid_scores].astype(int)
            llm = llm[valid_scores].astype(int)

            if reference.empty:
                continue

            run_count = (
                group.loc[valid & valid_scores, "run_id"].nunique()
                if "run_id" in group.columns
                else 1
            )

            results.append(
                _calculate_metrics(
                    reference.tolist(),
                    llm.tolist(),
                    judge,
                    strategy,
                    dimension,
                    reference_type,
                    run_count,
                )
            )

    return pd.DataFrame(results)


def evaluate_human_agreement(
    predictions: pd.DataFrame,
    human_annotations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare LLM readability and efficiency scores
    against human annotations.
    """

    required_predictions = {
        "sample_id",
        "judge_name",
        "prompt_strategy",
        "status",
        "readability_score",
        "efficiency_score",
    }

    required_human = {
        "sample_id",
        "readability_score",
        "efficiency_score",
    }

    _validate_columns(
        predictions,
        required_predictions,
        "Predictions",
    )

    _validate_columns(
        human_annotations,
        required_human,
        "Human annotations",
    )

    human = human_annotations.copy()

    _validate_reference_data(human, "Human annotations")

    human = human.rename(
        columns={
            "readability_score": "readability_reference",
            "efficiency_score": "efficiency_reference",
        }
    )

    return _evaluate_agreement(
        predictions,
        human,
        HUMAN_DIMENSIONS,
        "human",
    )


def evaluate_ground_truth(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare all four LLM dimensions against ground truth.
    """

    required_predictions = {
        "sample_id",
        "judge_name",
        "prompt_strategy",
        "status",
        *[
            f"{dimension}_score"
            for dimension in DIMENSIONS
        ],
    }

    required_ground_truth = {
        "sample_id",
        *DIMENSIONS,
    }

    _validate_columns(
        predictions,
        required_predictions,
        "Predictions",
    )

    _validate_columns(
        ground_truth,
        required_ground_truth,
        "Ground truth",
    )

    reference = ground_truth.copy()

    _validate_reference_data(reference, "Ground truth")

    reference = reference.rename(
        columns={
            dimension: f"{dimension}_reference"
            for dimension in DIMENSIONS
        }
    )

    return _evaluate_agreement(
        predictions,
        reference,
        DIMENSIONS,
        "ground_truth",
    )


def save_agreement_results(
    human_results: pd.DataFrame,
    ground_truth_results: pd.DataFrame,
    output_path="results/metrics.csv",
) -> pd.DataFrame:
    """Combine and save both agreement evaluation tracks."""

    combined = pd.concat(
        [human_results, ground_truth_results],
        ignore_index=True,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(output, index=False)

    return combined
