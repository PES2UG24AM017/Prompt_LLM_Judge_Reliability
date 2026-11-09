
"""
Run adversarial bias analysis on pointwise experiment results.
"""

from pathlib import Path

import pandas as pd

from src.evaluation.data_adapter import load_pointwise_predictions
from src.evaluation.bias_analysis import analyze_adversarial_bias


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "results" / "adversarial_bias.csv"

def main():
    """Execute adversarial bias analysis."""

    print("Loading pointwise experiment results...")

    predictions = load_pointwise_predictions()

    # Derive a shared identifier for original-adversarial pairs.
    predictions["pair_id"] = predictions["sample_id"].str.replace(
        "_adv",
        "",
        regex=False,
    )

    # Normalize run IDs for pairing only.
    # Original experiment run IDs remain unchanged in the source data.
    predictions["run_id"] = predictions["pair_id"]

    print("Prediction records:", len(predictions))

    print("\nCalculating adversarial bias...")

    results = analyze_adversarial_bias(predictions)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nAdversarial bias results:")
    print(results.to_string(index=False))

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()