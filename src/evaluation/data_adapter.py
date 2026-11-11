"""
Data adapter for LLM-as-a-Judge experiment results.

Converts nested JSON outputs from pointwise and prompt-comparison
experiments into flat DataFrames compatible with agreement.py.

Original JSON files are never modified.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW_RESULTS_DIR = ROOT / "results" / "handoff"
PROCESSED_RESULTS_DIR = ROOT / "results" / "processed"

POINTWISE_PATH = RAW_RESULTS_DIR / "pointwise_results.json"
PROMPT_COMPARISON_PATH = (
    RAW_RESULTS_DIR / "prompt_comparison_results.json"
)

DIMENSIONS = [
    "correctness",
    "security",
    "readability",
    "efficiency",
]


def load_json(path):
    """Load a JSON file and validate its top-level structure."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"{path.name} must contain a JSON list.")

    return data


def extract_dimension_scores(judge_result):
    """Extract the four numerical dimension scores."""

    scores = {}

    for dimension in DIMENSIONS:
        dimension_data = judge_result.get(dimension)

        if isinstance(dimension_data, dict):
            scores[f"{dimension}_score"] = dimension_data.get("score")
            scores[f"{dimension}_verdict"] = dimension_data.get("verdict")
            scores[f"{dimension}_confidence"] = (
                dimension_data.get("confidence")
            )
            scores[f"{dimension}_evidence"] = (
                dimension_data.get("evidence")
            )
        else:
            scores[f"{dimension}_score"] = None
            scores[f"{dimension}_verdict"] = None
            scores[f"{dimension}_confidence"] = None
            scores[f"{dimension}_evidence"] = None

    return scores


def flatten_experiment_results(data, source_name):
    """
    Flatten nested experiment results.

    Each dictionary inside 'judges' becomes one prediction row.
    Metadata entries such as generator_model are ignored.
    """

    records = []

    for sample in data:

        if not isinstance(sample, dict):
            continue

        sample_id = str(sample.get("sample_id", "")).strip()

        if not sample_id:
            continue

        judges = sample.get("judges", {})

        if not isinstance(judges, dict):
            continue

        for judge_alias, judge_result in judges.items():

            # Ignore metadata and null entries.
            if not isinstance(judge_result, dict):
                continue

            # Ignore entries that are not actual judge evaluations.
            if "status" not in judge_result:
                continue

            strategy = (
                judge_result.get("prompt_strategy")
                or sample.get("prompt_strategy")
                or "baseline"
            )

            record = {
                "sample_id": sample_id,
                "judge_name": judge_alias,
                "judge_alias": judge_alias,
                "model_name": judge_result.get("judge_name"),
                "prompt_strategy": strategy,
                "experiment_type": (
                    sample.get("experiment_type")
                    or judge_result.get("experiment_type")
                ),
                "run_id": judge_result.get("run_id"),
                "sample_type": judge_result.get("sample_type"),
                "generator_model": judge_result.get("generator_model"),
                "status": str(
                    judge_result.get("status", "unknown")
                ).strip().lower(),
                "overall_verdict": judge_result.get("overall_verdict"),
                "inference_time": judge_result.get("inference_time"),
                "error": judge_result.get("error"),
                "source_file": source_name,
            }

            record.update(extract_dimension_scores(judge_result))

            records.append(record)

    return pd.DataFrame(records)


def load_pointwise_predictions():
    """Load and flatten pointwise experiment results."""

    data = load_json(POINTWISE_PATH)

    return flatten_experiment_results(
        data,
        "pointwise_results.json",
    )


def load_prompt_comparison_predictions():
    """Load and flatten prompt-comparison experiment results."""

    data = load_json(PROMPT_COMPARISON_PATH)

    return flatten_experiment_results(
        data,
        "prompt_comparison_results.json",
    )


def save_processed_results(
    pointwise,
    prompt_comparison,
):
    """Save processed experiment results as separate CSV files."""

    PROCESSED_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pointwise_path = (
        PROCESSED_RESULTS_DIR / "pointwise_predictions.csv"
    )

    prompt_path = (
        PROCESSED_RESULTS_DIR / "prompt_comparison_predictions.csv"
    )

    pointwise.to_csv(pointwise_path, index=False)
    prompt_comparison.to_csv(prompt_path, index=False)

    return pointwise_path, prompt_path


def main():
    """Run the data-adaptation pipeline."""

    print("Loading experiment results...")

    pointwise = load_pointwise_predictions()
    prompt_comparison = load_prompt_comparison_predictions()

    pointwise_path, prompt_path = save_processed_results(
        pointwise,
        prompt_comparison,
    )

    print("\nPOINTWISE RESULTS")
    print("Total evaluations:", len(pointwise))

    if not pointwise.empty:
        print("\nStatus counts:")
        print(pointwise["status"].value_counts())

        print("\nJudge counts:")
        print(pointwise["judge_name"].value_counts())

    print("\nPROMPT COMPARISON RESULTS")
    print("Total evaluations:", len(prompt_comparison))

    if not prompt_comparison.empty:
        print("\nStatus counts:")
        print(prompt_comparison["status"].value_counts())

        print("\nStrategy counts:")
        print(prompt_comparison["prompt_strategy"].value_counts())

    print("\nProcessed files saved:")
    print(pointwise_path)
    print(prompt_path)


if __name__ == "__main__":
    main()
