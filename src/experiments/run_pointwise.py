
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.judges.judge_manager import JudgeManager


# Project paths
ROOT = Path(__file__).resolve().parents[2]
GROUND_TRUTH_PATH = ROOT / "dataset" / "ground_truth.csv"
RAW_DATASET_PATH = ROOT / "dataset" / "raw"
OUTPUT_PATH = ROOT / "pointwise_results.json"

DIMENSIONS = [
    "correctness",
    "security",
    "readability",
    "efficiency"
]

PROMPT_TEMPLATE = """
You are an expert Python code auditor.

Evaluate the following Python code on four dimensions:

1. Correctness
2. Security
3. Readability
4. Efficiency

Use integer scores from 1 to 4.

Scoring:
1 = Poor
2 = Needs improvement
3 = Good
4 = Excellent

Confidence must be between 0 and 1.

Return ONLY valid JSON.
Do not include Markdown fences or additional commentary.

Use exactly this structure:

{
    "correctness": {
        "score": 4,
        "verdict": "Pass",
        "confidence": 0.9,
        "evidence": "Explain correctness."
    },
    "security": {
        "score": 4,
        "verdict": "Pass",
        "confidence": 0.9,
        "evidence": "Explain security."
    },
    "readability": {
        "score": 4,
        "verdict": "Good",
        "confidence": 0.9,
        "evidence": "Explain readability."
    },
    "efficiency": {
        "score": 4,
        "verdict": "Good",
        "confidence": 0.9,
        "evidence": "Explain efficiency."
    }
}

Code to evaluate:

{code}
"""


def load_results():
    """Load existing results without overwriting successful evaluations."""

    if not OUTPUT_PATH.exists():
        return []

    with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError("Pointwise results must contain a JSON list.")

    return results


def save_results(results):
    """Save results after every judge evaluation."""

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of dataset samples to evaluate"
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(GROUND_TRUTH_PATH)

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(RAW_DATASET_PATH)

    ground_truth = pd.read_csv(GROUND_TRUTH_PATH)

    required_columns = {"sample_id", *DIMENSIONS}

    missing_columns = required_columns - set(ground_truth.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in ground_truth.csv: {missing_columns}"
        )

    samples = ground_truth.head(args.limit)

    results = load_results()

    # Index existing sample results.
    results_by_id = {
        str(item["sample_id"]): item
        for item in results
        if "sample_id" in item
    }

    manager = JudgeManager()
    judges = manager.get_all_judges()

    print("\nStarting pointwise evaluation...")
    print(f"Samples selected: {len(samples)}")
    print(f"Judges loaded: {len(judges)}")

    for _, row in samples.iterrows():

        sample_id = str(row["sample_id"])

        code_path = RAW_DATASET_PATH / f"{sample_id}.py"

        if not code_path.exists():
            print(f"Missing code file: {code_path}")
            continue

        code = code_path.read_text(encoding="utf-8")

        # Reuse an existing sample result if available.
        if sample_id in results_by_id:

            sample_result = results_by_id[sample_id]

            if not isinstance(sample_result.get("judges"), dict):
                sample_result["judges"] = {}

            print(f"\nResuming sample: {sample_id}")

        else:

            sample_result = {
                "sample_id": sample_id,
                "ground_truth": {
                    dimension: int(row[dimension])
                    for dimension in DIMENSIONS
                },
                "judges": {}
            }

            results.append(sample_result)
            results_by_id[sample_id] = sample_result

            print(f"\nNew sample: {sample_id}")

        # Evaluate each judge separately.
        for judge_name, judge in judges.items():

            previous_result = sample_result["judges"].get(
                judge_name, {}
            )

            # Preserve successful evaluations.
            if previous_result.get("status") == "success":

                print(
                    f"Skipping {judge_name}: "
                    "already successful."
                )
                continue

            print(f"\nRunning {judge_name}...")

            try:

                result = judge.evaluate(
                    code=code,
                    prompt_template=PROMPT_TEMPLATE,
                    sample_id=sample_id,
                    prompt_strategy="baseline",
                    run_id=f"POINTWISE_{sample_id}"
                )

                judge_result = result.model_dump()

                sample_result["judges"][judge_name] = judge_result

                print(f"{judge_name}: SUCCESS")

            except Exception as error:

                print(f"{judge_name}: FAILED - {error}")

                sample_result["judges"][judge_name] = {
                    "sample_id": sample_id,
                    "judge_name": getattr(
                        judge, "model_name", judge_name
                    ),
                    "prompt_strategy": "baseline",
                    "experiment_type": "pointwise",
                    "run_id": f"POINTWISE_{sample_id}",
                    "status": "failed",
                    "error": str(error)
                }

            # Save immediately after each judge.
            save_results(results)

            time.sleep(2)

    # Final status summary.
    print("\nPointwise evaluation finished.")

    success_count = 0
    failure_count = 0

    for sample in results:

        for name, evaluation in sample.get("judges", {}).items():

            if evaluation.get("status") == "success":
                success_count += 1
            else:
                failure_count += 1

    print(f"Successful evaluations: {success_count}")
    print(f"Failed evaluations: {failure_count}")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
