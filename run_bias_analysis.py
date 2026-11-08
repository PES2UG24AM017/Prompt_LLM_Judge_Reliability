"""
Run all bias analyses for the LLM-as-a-Judge project.

Input files:
    results/predictions.csv
    results/pairwise_results.csv

Output files:
    results/bias/adversarial_bias.csv
    results/bias/self_enhancement_bias.csv
    results/bias/position_bias.csv
    results/bias/verbosity_bias.csv
"""

from pathlib import Path
import pandas as pd
from src.evaluation.bias_analysis import (
    analyze_adversarial_bias,
    analyze_self_enhancement_bias,
    analyze_position_bias,
    analyze_verbosity_bias,
)

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "bias"

PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"
PAIRWISE_PATH = RESULTS_DIR / "pairwise_results.csv"

# Fill this mapping after Ananya confirms the exact model names.
# Example:
# MODEL_FAMILY_MAPPING = {
#     "Gemini": "google",
#     "Google": "google",
#     "GPT-4o": "openai",
#     "OpenAI": "openai",
# }
MODEL_FAMILY_MAPPING = {}


def save_result(name: str, dataframe: pd.DataFrame) -> None:
    """Save a bias analysis result as CSV."""

    output_path = OUTPUT_DIR / f"{name}.csv"

    dataframe.to_csv(output_path, index=False)

    print(f"\n{name.replace('_', ' ').title()}")
    print(dataframe.to_string(index=False))
    print(f"Saved to: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "Missing results/predictions.csv. "
            "Waiting for Ananya's LLM predictions."
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)

    print("Loaded predictions:", len(predictions))

    # Analyses using pointwise predictions.
    prediction_analyses = {
        "adversarial_bias": lambda: analyze_adversarial_bias(
            predictions
        ),
        "self_enhancement_bias": lambda: analyze_self_enhancement_bias(
            predictions,
            family_mapping=MODEL_FAMILY_MAPPING,
        ),
        "verbosity_bias": lambda: analyze_verbosity_bias(
            predictions
        ),
    }

    for name, analysis_function in prediction_analyses.items():
        try:
            result = analysis_function()
            save_result(name, result)

        except ValueError as error:
            print(f"\nCould not complete {name}: {error}")

    # Position bias requires separate pairwise experiment results.
    if PAIRWISE_PATH.exists():
        pairwise_results = pd.read_csv(PAIRWISE_PATH)

        print("\nLoaded pairwise records:", len(pairwise_results))

        try:
            result = analyze_position_bias(pairwise_results)
            save_result("position_bias", result)

        except ValueError as error:
            print(f"\nCould not complete position bias: {error}")

    else:
        print(
            "\nSkipping position bias: "
            "results/pairwise_results.csv is not available yet."
        )

    print("\nBias analysis processing completed.")


if __name__ == "__main__":
    main()
