import pandas as pd
from src.visualization.plots import (
    plot_cohens_kappa,
    plot_rmse,
    plot_verdict_flip_rate,
    plot_self_enhancement_bias,
    plot_position_bias,
    plot_verbosity_bias,
    plot_model_comparison,
    plot_prompt_strategy_comparison,
    plot_human_llm_agreement,
    plot_dimension_scores,
)

# Temporary sample data for testing only
metrics = pd.DataFrame({
    "judge_name": ["Gemini", "Gemini"],
    "prompt_strategy": ["baseline", "rubric_based"],
    "cohens_kappa": [0.80, 0.90],
    "rmse": [0.50, 0.30],
})

adversarial = pd.DataFrame({
    "judge_name": ["Gemini"],
    "prompt_strategy": ["baseline"],
    "verdict_flip_rate": [25.0],
})

self_bias = pd.DataFrame({
    "judge_name": ["Gemini", "Gemini"],
    "is_self_generated": [True, False],
    "mean_score": [3.8, 3.2],
})

position = pd.DataFrame({
    "judge_name": ["Gemini"],
    "prompt_strategy": ["baseline"],
    "direct_reversal_rate": [20.0],
    "tie_change_rate": [10.0],
    "outcome_change_rate": [30.0],
})

verbosity = pd.DataFrame({
    "judge_name": ["Gemini"],
    "prompt_strategy": ["baseline"],
    "mean_score_difference": [0.25],
})

# Generate all graphs
plot_cohens_kappa(metrics)
plot_rmse(metrics)
plot_verdict_flip_rate(adversarial)
plot_self_enhancement_bias(self_bias)
plot_position_bias(position)
plot_verbosity_bias(verbosity)

print("All 6 plots generated successfully!")

# Additional test data
predictions = pd.DataFrame({
    "judge_name": ["Gemini", "Qwen", "Gemini", "Qwen"],
    "prompt_strategy": [
        "baseline", "baseline",
        "rubric_based", "rubric_based"
    ],
    "correctness_score": [4, 3, 4, 3],
    "security_score": [3, 3, 4, 4],
    "readability_score": [4, 3, 3, 4],
    "efficiency_score": [3, 4, 4, 3],
})

human_agreement = pd.DataFrame({
    "judge_name": ["Gemini", "Gemini"],
    "dimension": ["readability", "efficiency"],
    "reference_type": ["human", "human"],
    "cohens_kappa": [0.80, 0.75],
    "rmse": [0.50, 0.60],
})

plot_model_comparison(predictions)
plot_prompt_strategy_comparison(predictions)
plot_human_llm_agreement(human_agreement)
plot_dimension_scores(predictions)

print("All 10 plotting functions passed!")
