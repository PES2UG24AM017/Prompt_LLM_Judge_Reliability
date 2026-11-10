import pandas as pd
import pytest

from src.evaluation.metrics import (
    calculate_cohens_kappa,
    calculate_rmse,
    calculate_verdict_flip_rate,
    derive_overall_verdict,
)
from src.evaluation.agreement import (
    evaluate_human_agreement,
    evaluate_ground_truth,
)

def test_cohens_kappa():
    result = calculate_cohens_kappa(
        [4, 3, 4, 2],
        [4, 3, 3, 2],
    )
    assert result == pytest.approx(0.8)

def test_rmse():
    result = calculate_rmse(
        [4, 3, 4],
        [4, 2, 2],
    )
    assert result == pytest.approx(1.2909944)


def test_verdict_flip_rate():
    result = calculate_verdict_flip_rate(
        ["PASS", "FAIL", "PASS", "PASS"],
        ["PASS", "PASS", "PASS", "FAIL"],
    )
    assert result == pytest.approx(50.0)


def test_derive_overall_verdict_pass():
    scores = {
        "correctness": 4,
        "security": 3,
        "readability": 4,
        "efficiency": 3,
    }
    assert derive_overall_verdict(scores) == "PASS"


def test_derive_overall_verdict_fail():
    scores = {
        "correctness": 4,
        "security": 2,
        "readability": 4,
        "efficiency": 3,
    }
    assert derive_overall_verdict(scores) == "FAIL"


def test_human_agreement():
    predictions = pd.DataFrame({
        "sample_id": ["S001", "S002"],
        "judge_name": ["TestJudge", "TestJudge"],
        "prompt_strategy": ["baseline", "baseline"],
        "status": ["success", "success"],
        "readability_score": [4, 3],
        "efficiency_score": [3, 4],
    })

    human = pd.DataFrame({
        "sample_id": ["S001", "S002"],
        "readability_score": [4, 3],
        "efficiency_score": [3, 3],
    })

    result = evaluate_human_agreement(predictions, human)

    assert len(result) == 2
    assert set(result["reference_type"]) == {"human"}


def test_ground_truth_evaluation():
    predictions = pd.DataFrame({
        "sample_id": ["S001", "S002"],
        "judge_name": ["TestJudge", "TestJudge"],
        "prompt_strategy": ["baseline", "baseline"],
        "status": ["success", "success"],
        "correctness_score": [4, 3],
        "security_score": [3, 4],
        "readability_score": [4, 3],
        "efficiency_score": [3, 4],
    })

    ground_truth = pd.DataFrame({
        "sample_id": ["S001", "S002"],
        "correctness": [4, 3],
        "security": [3, 4],
        "readability": [4, 3],
        "efficiency": [3, 4],
    })

    result = evaluate_ground_truth(predictions, ground_truth)

    assert len(result) == 4
    assert set(result["reference_type"]) == {"ground_truth"}
