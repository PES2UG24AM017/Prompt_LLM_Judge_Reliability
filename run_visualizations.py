
"""
Generate visualizations using actual experiment results.
"""

from pathlib import Path

import pandas as pd

from src.visualization.plots import (
    plot_cohens_kappa,
    plot_rmse,
    plot_verdict_flip_rate,
    plot_position_bias,
    plot_model_comparison,
    plot_prompt_strategy_comparison,
    plot_human_llm_agreement,
    plot_dimension_scores,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROCESSED = RESULTS / "processed"
FIGURES = RESULTS / "figures"


def load_results(path):
    """Load a required CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")

    return pd.read_csv(path)


def successful_predictions(data):
    """Keep successful evaluations and numeric scores."""
    result = data[
        data["status"].astype(str).str.strip().str.lower() == "success"
    ].copy()

    score_columns = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    for column in score_columns:
        result[column] = pd.to_numeric(
            result[column], errors="coerce"
        )

    return result


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Loading actual experiment results...")

    pointwise = load_results(
        PROCESSED / "pointwise_predictions.csv"
    )

    prompt_comparison = load_results(
        PROCESSED / "prompt_comparison_predictions.csv"
    )

    metrics = load_results(RESULTS / "metrics.csv")
    adversarial = load_results(RESULTS / "adversarial_bias.csv")
    position = load_results(RESULTS / "position_bias.csv")

    pointwise = successful_predictions(pointwise)
    prompt_comparison = successful_predictions(prompt_comparison)

    print("Pointwise successful records:", len(pointwise))
    print("Prompt comparison successful records:", len(prompt_comparison))

    print("\nGenerating agreement visualizations...")

    plot_cohens_kappa(
        metrics,
        FIGURES / "cohens_kappa.png",
    )

    plot_rmse(
        metrics,
        FIGURES / "rmse_comparison.png",
    )

    plot_human_llm_agreement(
        metrics,
        FIGURES / "human_llm_agreement.png",
    )

    print("Generating evaluation visualizations...")

    plot_model_comparison(
        pointwise,
        FIGURES / "model_comparison.png",
    )

    plot_dimension_scores(
        pointwise,
        FIGURES / "dimension_scores.png",
    )

    plot_prompt_strategy_comparison(
        prompt_comparison,
        FIGURES / "prompt_strategy_comparison.png",
    )

    print("Generating bias visualizations...")

    plot_verdict_flip_rate(
        adversarial,
        FIGURES / "verdict_flip_rate.png",
    )

    plot_position_bias(
        position,
        FIGURES / "position_bias.png",
    )

    print("\nSkipped visualizations:")
    print("- Self-enhancement: generator model information unavailable.")
    print("- Verbosity: no validated concise-versus-verbose experiment data.")

    print("\nVisualization generation completed.")

    print("\nGenerated figures:")
    for figure in sorted(FIGURES.glob("*.png")):
        print("-", figure.name)


if __name__ == "__main__":
    main()
