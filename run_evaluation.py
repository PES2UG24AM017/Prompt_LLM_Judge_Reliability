"""
Run human-LLM and LLM-ground-truth agreement evaluation.

Inputs:
    dataset/ground_truth.csv
    dataset/human_annotations.csv
    results/raw/pointwise_results.json

Outputs:
    results/processed/pointwise_predictions.csv
    results/metrics.csv
"""

from pathlib import Path

import pandas as pd

from src.evaluation.agreement import (
    evaluate_human_agreement,
    evaluate_ground_truth,
    save_agreement_results,
)
from src.evaluation.data_adapter import load_pointwise_predictions


ROOT = Path(__file__).resolve().parent

GROUND_TRUTH_PATH = ROOT / "dataset" / "ground_truth.csv"
HUMAN_ANNOTATIONS_PATH = ROOT / "dataset" / "human_annotations.csv"
OUTPUT_PATH = ROOT / "results" / "metrics.csv"


def main():
    """Execute both agreement evaluation tracks."""

    for path in [GROUND_TRUTH_PATH, HUMAN_ANNOTATIONS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading reference datasets and pointwise predictions...")

    ground_truth = pd.read_csv(GROUND_TRUTH_PATH)
    human_annotations = pd.read_csv(HUMAN_ANNOTATIONS_PATH)
    predictions = load_pointwise_predictions()

    print(f"Ground truth records: {len(ground_truth)}")
    print(f"Human annotation records: {len(human_annotations)}")
    print(f"Prediction records: {len(predictions)}")

    print("\nCalculating human-LLM agreement...")
    human_results = evaluate_human_agreement(
        predictions,
        human_annotations,
    )

    print("\nCalculating LLM-ground-truth agreement...")
    ground_truth_results = evaluate_ground_truth(
        predictions,
        ground_truth,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    combined = save_agreement_results(
        human_results,
        ground_truth_results,
        output_path=OUTPUT_PATH,
    )

    if combined.empty:
        print("\nWarning: No valid agreement results were generated.")
    else:
        print("\nEvaluation completed successfully!")
        print(combined.to_string(index=False))

    print(f"\nSaved results to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()