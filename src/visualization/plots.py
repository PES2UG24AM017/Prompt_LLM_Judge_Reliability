"""
Visualization utilities for the LLM-as-a-Judge reliability project.

Generates:
1. Cohen's Kappa comparison
2. RMSE comparison
3. Verdict Flip Rate comparison
4. Bias analysis visualizations
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_plot(output_path):
    """Save the current plot and close the figure."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cohens_kappa(
    metrics: pd.DataFrame,
    output_path="results/figures/cohens_kappa.png",
):
    """Compare Cohen's Kappa across judges and prompt strategies."""

    data = metrics[metrics["cohens_kappa"].notna()].copy()

    if data.empty:
        raise ValueError("No valid Cohen's Kappa values available.")

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["prompt_strategy"].astype(str)
    )

    plt.figure(figsize=(10, 6))
    plt.bar(data["group"], data["cohens_kappa"])
    plt.axhline(0, linestyle="--", linewidth=1)

    plt.title("Cohen's Kappa Comparison")
    plt.xlabel("Judge - Prompt Strategy")
    plt.ylabel("Quadratic Weighted Cohen's Kappa")
    plt.xticks(rotation=35, ha="right")

    _save_plot(output_path)


def plot_rmse(
    metrics: pd.DataFrame,
    output_path="results/figures/rmse_comparison.png",
):
    """Compare RMSE across judges and prompt strategies."""

    data = metrics[metrics["rmse"].notna()].copy()

    if data.empty:
        raise ValueError("No valid RMSE values available.")

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["prompt_strategy"].astype(str)
    )

    plt.figure(figsize=(10, 6))
    plt.bar(data["group"], data["rmse"])

    plt.title("RMSE Comparison")
    plt.xlabel("Judge - Prompt Strategy")
    plt.ylabel("Root Mean Squared Error")
    plt.xticks(rotation=35, ha="right")

    _save_plot(output_path)


def plot_verdict_flip_rate(
    bias_results: pd.DataFrame,
    output_path="results/figures/verdict_flip_rate.png",
):
    """Visualize adversarial Verdict Flip Rate."""

    required = {
        "judge_name",
        "prompt_strategy",
        "verdict_flip_rate",
    }

    missing = required - set(bias_results.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    data = bias_results.copy()

    if data.empty:
        raise ValueError("No verdict flip results available.")

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["prompt_strategy"].astype(str)
    )

    plt.figure(figsize=(10, 6))
    plt.bar(data["group"], data["verdict_flip_rate"])

    plt.title("Adversarial Verdict Flip Rate")
    plt.xlabel("Judge - Prompt Strategy")
    plt.ylabel("Verdict Flip Rate (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=35, ha="right")

    _save_plot(output_path)


def plot_self_enhancement_bias(
    bias_results: pd.DataFrame,
    output_path="results/figures/self_enhancement_bias.png",
):
    """Compare average scores on self-generated and other-generated code."""

    required = {
        "judge_name",
        "is_self_generated",
        "mean_score",
    }

    missing = required - set(bias_results.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if bias_results.empty:
        raise ValueError("No self-enhancement results available.")

    pivot = bias_results.pivot(
        index="judge_name",
        columns="is_self_generated",
        values="mean_score",
    )

    pivot = pivot.rename(
        columns={
            False: "Other-generated",
            True: "Self-generated",
        }
    )

    ax = pivot.plot(kind="bar", figsize=(9, 6))

    ax.set_title("Self-Enhancement Bias")
    ax.set_xlabel("Judge")
    ax.set_ylabel("Mean Score")
    ax.legend(title="Code Source")

    _save_plot(output_path)


def plot_position_bias(
    bias_results: pd.DataFrame,
    output_path="results/figures/position_bias.png",
):
    """Visualize direct reversals, tie changes and outcome changes."""

    required = {
        "judge_name",
        "prompt_strategy",
        "direct_reversal_rate",
        "tie_change_rate",
        "outcome_change_rate",
    }

    missing = required - set(bias_results.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if bias_results.empty:
        raise ValueError("No position bias results available.")

    data = bias_results.copy()

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["prompt_strategy"].astype(str)
    )

    plot_data = data.set_index("group")[
        [
            "direct_reversal_rate",
            "tie_change_rate",
            "outcome_change_rate",
        ]
    ]

    plot_data.columns = [
        "Direct Reversal",
        "Tie Change",
        "Any Outcome Change",
    ]

    ax = plot_data.plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.set_title("Position Bias Analysis")
    ax.set_xlabel("Judge - Prompt Strategy")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Change Type")

    plt.xticks(rotation=35, ha="right")

    _save_plot(output_path)

def plot_verbosity_bias(
    bias_results: pd.DataFrame,
    output_path="results/figures/verbosity_bias.png",
):
    """Visualize score differences between verbose and concise code."""

    required = {
        "judge_name",
        "prompt_strategy",
        "mean_score_difference",
    }

    missing = required - set(bias_results.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if bias_results.empty:
        raise ValueError("No verbosity bias results available.")

    data = bias_results.copy()

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["prompt_strategy"].astype(str)
    )

    plt.figure(figsize=(10, 6))
    plt.bar(data["group"], data["mean_score_difference"])
    plt.axhline(0, linestyle="--", linewidth=1)

    plt.title("Verbosity Bias")
    plt.xlabel("Judge - Prompt Strategy")
    plt.ylabel("Mean Score Difference (Verbose - Concise)")
    plt.xticks(rotation=35, ha="right")

    _save_plot(output_path)
    

def plot_model_comparison(
    predictions: pd.DataFrame,
    output_path="results/figures/model_comparison.png",
):
    """Compare average dimension scores across LLM judges."""

    score_columns = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    required = {"judge_name", *score_columns}
    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = predictions.copy()
    data["average_score"] = data[score_columns].mean(axis=1)

    summary = data.groupby("judge_name")["average_score"].mean()

    plt.figure(figsize=(9, 6))
    plt.bar(summary.index, summary.values)

    plt.title("Average Scores Across LLM Judges")
    plt.xlabel("LLM Judge")
    plt.ylabel("Mean Score (1-4)")

    _save_plot(output_path)


def plot_prompt_strategy_comparison(
    predictions: pd.DataFrame,
    output_path="results/figures/prompt_strategy_comparison.png",
):
    """Compare average scores across prompt strategies."""

    score_columns = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    required = {"prompt_strategy", *score_columns}
    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = predictions.copy()
    data["average_score"] = data[score_columns].mean(axis=1)

    summary = (
        data.groupby("prompt_strategy")["average_score"].mean()
    )

    plt.figure(figsize=(9, 6))
    plt.bar(summary.index, summary.values)

    plt.title("Prompt Strategy Comparison")
    plt.xlabel("Prompt Strategy")
    plt.ylabel("Mean Score (1-4)")
    plt.xticks(rotation=25, ha="right")

    _save_plot(output_path)

def plot_human_llm_agreement(
    agreement_results: pd.DataFrame,
    output_path="results/figures/human_llm_agreement.png",
):
    """Visualize human-LLM agreement using Kappa and RMSE."""

    required = {
        "judge_name",
        "dimension",
        "reference_type",
        "cohens_kappa",
        "rmse",
    }

    missing = required - set(agreement_results.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = agreement_results[
        agreement_results["reference_type"] == "human"
    ].copy()

    if data.empty:
        raise ValueError("No human agreement results available.")

    data["group"] = (
        data["judge_name"].astype(str)
        + " - "
        + data["dimension"].astype(str)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    valid_kappa = data.dropna(subset=["cohens_kappa"])

    axes[0].bar(
        valid_kappa["group"],
        valid_kappa["cohens_kappa"],
    )
    axes[0].set_title("Human-LLM Cohen's Kappa")
    axes[0].set_ylabel("Weighted Kappa")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(data["group"], data["rmse"])
    axes[1].set_title("Human-LLM RMSE")
    axes[1].set_ylabel("RMSE (lower is better)")
    axes[1].tick_params(axis="x", rotation=45)

    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dimension_scores(
    predictions: pd.DataFrame,
    output_path="results/figures/dimension_scores.png",
):
    """Compare average scores across the four evaluation dimensions."""

    score_columns = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    missing = set(score_columns) - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    means = predictions[score_columns].mean()

    dimension_names = [
        "Correctness",
        "Security",
        "Readability",
        "Efficiency",
    ]

    plt.figure(figsize=(9, 6))
    plt.bar(dimension_names, means.values)

    plt.title("Average Scores by Evaluation Dimension")
    plt.xlabel("Evaluation Dimension")
    plt.ylabel("Mean Score (1-4)")
    plt.ylim(0, 4)

    _save_plot(output_path)

