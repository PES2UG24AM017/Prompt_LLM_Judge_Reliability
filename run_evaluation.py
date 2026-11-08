"""
Run agreement evaluation for the LLM-as-a-Judge project.

Inputs:
    dataset/ground_truth.csv
    dataset/human_annotations.csv
    results/predictions.csv

Output:
    results/metrics.csv
"""

from pathlib import Path
import pandas as pd
from src.evaluation.agreement import (
    evaluate_human_agreement,
    evaluate_ground_truth,
    save_agreement_results,
)

ROOT = Path(__file__).resolve().parent

GROUND_TRUTH_PATH = ROOT / "dataset" / "ground_truth.csv"
HUMAN_ANNOTATIONS_PATH = ROOT / "dataset" / "human_annotations.csv"
PREDICTIONS_PATH = ROOT / "results" / "predictions.csv"
OUTPUT_PATH = ROOT / "results" / "metrics.csv"


def main():
    """Execute both agreement evaluation tracks."""

    # Check required input files.
    required_files = [
        GROUND_TRUTH_PATH,
        HUMAN_ANNOTATIONS_PATH,
        PREDICTIONS_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("Loading reference datasets...")

    ground_truth = pd.read_csv(GROUND_TRUTH_PATH)
    human_annotations = pd.read_csv(HUMAN_ANNOTATIONS_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    print(f"Ground truth records: {len(ground_truth)}")
    print(f"Human annotation records: {len(human_annotations)}")
    print(f"Prediction records: {len(predictions)}")

    # Human-LLM agreement: readability and efficiency.
    print("\nCalculating human-LLM agreement...")

    human_results = evaluate_human_agreement(
        predictions,
        human_annotations,
    )

    # LLM-ground-truth evaluation: all four dimensions.
    print("\nCalculating LLM-ground-truth evaluation...")

    ground_truth_results = evaluate_ground_truth(
        predictions,
        ground_truth,
    )

    # Save both evaluation tracks.
    combined = save_agreement_results(
        human_results,
        ground_truth_results,
        output_path=OUTPUT_PATH,
    )

    if combined.empty:
        print(
            "\nWarning: No valid agreement results were generated. "
            "Check prediction sample IDs and successful records."
        )
    else:
        print("\nEvaluation completed successfully!")
        print("\nResults:")
        print(combined.to_string(index=False))

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
