
"""Generate visualizations from existing experiment results."""

import json
from pathlib import Path

import pandas as pd

from src.evaluation.bias_analysis import analyze_position_bias
from src.visualization.plots import (
    plot_cohens_kappa,
    plot_rmse,
    plot_model_comparison,
    plot_prompt_strategy_comparison,
    plot_human_llm_agreement,
    plot_dimension_scores,
    plot_position_bias,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROCESSED = RESULTS / "processed"
FIGURES = RESULTS / "figures"
HANDOFF = RESULTS / "handoff"


def load_csv(path):
    if not path.exists():
        print(f"Skipping missing file: {path.name}")
        return None
    return pd.read_csv(path)


def successful_predictions(data):
    if data is None or data.empty:
        return pd.DataFrame()

    result = data[
        data["status"].astype(str).str.lower().str.strip() == "success"
    ].copy()

    columns = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    return result


def load_position_bias():
    path = HANDOFF / "bias_results.json"

    if not path.exists():
        return pd.DataFrame()

    with path.open(encoding="utf-8") as file:
        raw = json.load(file)

    records = []

    for item in raw:
        if item.get("status") != "success":
            continue
        if item.get("experiment_type") != "position_bias":
            continue

        order = item.get("order")

        if order not in ("original_as_A", "adversarial_as_A"):
            continue

        records.append({
            "pair_id": item["pair_id"],
            "judge_name": item["judge_name"],
            "prompt_strategy": "baseline",
            "run_id": item["pair_id"],
            "submission_a_id": (
                item["sample_a_id"]
                if order == "original_as_A"
                else item["sample_b_id"]
            ),
            "submission_b_id": (
                item["sample_b_id"]
                if order == "original_as_A"
                else item["sample_a_id"]
            ),
            "preferred_submission": str(
                item["overall_preference"]
            ).upper(),
            "submission_order": (
                "A_first"
                if order == "original_as_A"
                else "B_first"
            ),
            "status": "success",
        })

    if not records:
        return pd.DataFrame()

    return analyze_position_bias(pd.DataFrame(records))


def generate(title, function, *args):
    try:
        function(*args)
        print(f"Generated: {title}")
    except (ValueError, KeyError) as error:
        print(f"Skipped {title}: {error}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Loading existing experiment results...")

    pointwise = successful_predictions(
        load_csv(PROCESSED / "pointwise_predictions.csv")
    )

    prompt = successful_predictions(
        load_csv(PROCESSED / "prompt_comparison_predictions.csv")
    )

    metrics = load_csv(RESULTS / "metrics.csv")
    position = load_position_bias()

    print("Pointwise successful records:", len(pointwise))
    print("Prompt comparison successful records:", len(prompt))
    print("Position-bias judge summaries:", len(position))

    if metrics is not None and not metrics.empty:
        print("\nGenerating agreement graphs...")

        generate(
            "Cohen's Kappa",
            plot_cohens_kappa,
            metrics,
            FIGURES / "cohens_kappa.png",
        )

        generate(
            "RMSE",
            plot_rmse,
            metrics,
            FIGURES / "rmse_comparison.png",
        )

        generate(
            "Human-LLM agreement",
            plot_human_llm_agreement,
            metrics,
            FIGURES / "human_llm_agreement.png",
        )

    if not pointwise.empty:
        print("\nGenerating evaluation graphs...")

        generate(
            "Model comparison",
            plot_model_comparison,
            pointwise,
            FIGURES / "model_comparison.png",
        )

        generate(
            "Dimension scores",
            plot_dimension_scores,
            pointwise,
            FIGURES / "dimension_scores.png",
        )

    if not prompt.empty:
        generate(
            "Prompt strategy comparison",
            plot_prompt_strategy_comparison,
            prompt,
            FIGURES / "prompt_strategy_comparison.png",
        )

    if not position.empty:
        print("\nGenerating position-bias graph...")

        generate(
            "Position bias",
            plot_position_bias,
            position,
            FIGURES / "position_bias.png",
        )

    print("\nNot generated:")
    print("- Adversarial verdict flip: no validated summary available.")
    print("- Self-enhancement: generator-model attribution unavailable.")
    print("- Verbosity bias: no validated concise/verbose pairs.")

    print("\nAvailable figures:")
    for figure in sorted(FIGURES.glob("*.png")):
        print("-", figure.name)


if __name__ == "__main__":
    main()
