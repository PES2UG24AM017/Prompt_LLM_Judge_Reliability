import pandas as pd
import pytest

from src.evaluation.bias_analysis import (
    analyze_adversarial_bias,
    analyze_self_enhancement_bias,
    analyze_position_bias,
    analyze_verbosity_bias,
)

def test_adversarial_bias():
    data = pd.DataFrame([
        {
            "pair_id": "P001",
            "sample_type": "original",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "overall_verdict": "PASS",
            "status": "success",
        },
        {
            "pair_id": "P001",
            "sample_type": "adversarial",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "overall_verdict": "FAIL",
            "status": "success",
        },
    ])

    result = analyze_adversarial_bias(data)

    assert result.iloc[0]["total_pairs"] == 1
    assert result.iloc[0]["verdict_flips"] == 1
    assert result.iloc[0]["verdict_flip_rate"] == 100.0


def test_adversarial_bias_ignores_failed_records():
    data = pd.DataFrame([
        {
            "pair_id": "P001",
            "sample_type": "original",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "overall_verdict": "PASS",
            "status": "success",
        },
        {
            "pair_id": "P001",
            "sample_type": "adversarial",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "overall_verdict": "FAIL",
            "status": "failed",
        },
    ])

    with pytest.raises(ValueError):
        analyze_adversarial_bias(data)


def test_self_enhancement_bias():
    data = pd.DataFrame([
        {
            "judge_name": "Gemini",
            "generator_model": "Google",
            "correctness_score": 4,
            "security_score": 4,
            "readability_score": 4,
            "efficiency_score": 4,
            "status": "success",
        },
        {
            "judge_name": "Gemini",
            "generator_model": "OpenAI",
            "correctness_score": 3,
            "security_score": 3,
            "readability_score": 3,
            "efficiency_score": 3,
            "status": "success",
        },
    ])

    result = analyze_self_enhancement_bias(
        data,
        family_mapping={
            "Gemini": "google",
            "Google": "google",
            "OpenAI": "openai",
        },
    )

    self_result = result[result["is_self_generated"]]
    other_result = result[~result["is_self_generated"]]

    assert self_result.iloc[0]["mean_score"] == 4.0
    assert other_result.iloc[0]["mean_score"] == 3.0


def test_position_bias():
    data = pd.DataFrame([
        {
            "pair_id": "P001",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "submission_a_id": "S001",
            "submission_b_id": "S002",
            "preferred_submission": "A",
            "submission_order": "A_first",
            "status": "success",
        },
        {
            "pair_id": "P001",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "submission_a_id": "S001",
            "submission_b_id": "S002",
            "preferred_submission": "B",
            "submission_order": "B_first",
            "status": "success",
        },
    ])

    result = analyze_position_bias(data)

    assert result.iloc[0]["total_pairs"] == 1
    assert result.iloc[0]["preference_flips"] == 1
    assert result.iloc[0]["position_flip_rate"] == 100.0


def test_verbosity_bias():
    data = pd.DataFrame([
        {
            "pair_id": "P001",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "verbosity_variant": "concise",
            "correctness_score": 3,
            "security_score": 3,
            "readability_score": 3,
            "efficiency_score": 3,
            "status": "success",
        },
        {
            "pair_id": "P001",
            "judge_name": "Gemini",
            "prompt_strategy": "baseline",
            "run_id": "run_001",
            "verbosity_variant": "verbose",
            "correctness_score": 4,
            "security_score": 4,
            "readability_score": 4,
            "efficiency_score": 4,
            "status": "success",
        },
    ])

    result = analyze_verbosity_bias(data)

    assert result.iloc[0]["total_pairs"] == 1
    assert result.iloc[0]["mean_score_difference"] == 1.0
    assert result.iloc[0]["mean_absolute_difference"] == 1.0
