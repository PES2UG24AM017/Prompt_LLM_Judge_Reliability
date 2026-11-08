
import pandas as pd

from src.evaluation.agreement import (
    evaluate_human_agreement,
    evaluate_ground_truth,
)


# Load the actual project reference datasets
ground_truth = pd.read_csv("dataset/ground_truth.csv")
human_annotations = pd.read_csv("dataset/human_annotations.csv")


# TEMPORARY predictions for integration testing only.
# These are copied from ground truth, NOT actual LLM predictions.

predictions = ground_truth[
    [
        "sample_id",
        "correctness",
        "security",
        "readability",
        "efficiency",
    ]
].copy()

predictions = predictions.rename(
    columns={
        "correctness": "correctness_score",
        "security": "security_score",
        "readability": "readability_score",
        "efficiency": "efficiency_score",
    }
)

predictions["judge_name"] = "TestJudge"
predictions["prompt_strategy"] = "baseline"
predictions["status"] = "success"


# TEST 1: Human-LLM agreement
# Only original samples have human annotations.
original_ids = set(human_annotations["sample_id"])

human_predictions = predictions[
    predictions["sample_id"].isin(original_ids)
].copy()

human_results = evaluate_human_agreement(
    human_predictions,
    human_annotations,
)

print("\nTEST 1: Human-LLM Agreement")
print(human_results.to_string(index=False))


# TEST 2: LLM-Ground Truth evaluation
ground_truth_results = evaluate_ground_truth(
    predictions,
    ground_truth,
)

print("\nTEST 2: LLM-Ground Truth Evaluation")
print(ground_truth_results.to_string(index=False))


# Basic validation
assert len(human_results) == 2
assert len(ground_truth_results) == 4

assert set(human_results["reference_type"]) == {"human"}
assert set(ground_truth_results["reference_type"]) == {"ground_truth"}

print("\nSUCCESS: Both agreement tracks work with actual reference CSVs.")
print("NOTE: Predictions are temporary ground-truth copies, not LLM results.")
