
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.judges.judge_manager import JudgeManager
from src.experiments.run_pairwise import (
    PAIRWISE_PROMPT,
    extract_json,
    validate_pairwise_result,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

GROUND_TRUTH_PATH = ROOT / "dataset" / "ground_truth.csv"
RAW_DATASET_PATH = ROOT / "dataset" / "raw"
OUTPUT_PATH = ROOT / "bias_results.json"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_results():
    """Load existing results without losing successful evaluations."""

    if not OUTPUT_PATH.exists():
        return []

    with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError(
            "Existing bias_results.json must contain a JSON list."
        )

    return results


def save_results(results):
    """Save results after every judge evaluation."""

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def build_prompt(code_a, code_b):
    """Build the pairwise evaluation prompt."""

    return (
        PAIRWISE_PROMPT
        .replace("{code_a}", code_a)
        .replace("{code_b}", code_b)
    )


def map_preference_to_original(preference, order_name):
    """Convert A/B preference into original/adversarial identity."""

    if order_name == "original_as_A":
        mapping = {
            "A": "Original",
            "B": "Adversarial",
            "Tie": "Tie",
        }
    else:
        mapping = {
            "A": "Adversarial",
            "B": "Original",
            "Tie": "Tie",
        }

    return mapping[preference]


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Run LLM judge position-bias experiments."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of original samples to evaluate."
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    # Check dataset paths.
    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            f"Ground truth file not found: {GROUND_TRUTH_PATH}"
        )

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {RAW_DATASET_PATH}"
        )

    df = pd.read_csv(GROUND_TRUTH_PATH)

    required_columns = {"sample_id", "is_adversarial"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required CSV columns: {missing_columns}"
        )

    # Select original samples only.
    original_rows = df[
        df["is_adversarial"]
        .astype(str)
        .str.lower()
        .isin(["false", "0"])
    ].head(args.limit)

    if original_rows.empty:
        raise ValueError("No original samples found.")

    # Initialize all judges.
    manager = JudgeManager()
    judges = manager.get_all_judges()

    if not judges:
        raise RuntimeError("No judges were loaded.")

    # Load previously saved results.
    results = load_results()

    # Track completed successful evaluations.
    completed = {
        (
            item.get("pair_id"),
            item.get("judge_name"),
            item.get("order"),
        )
        for item in results
        if item.get("status") == "success"
    }

    print("\nStarting position-bias experiment...")
    print(f"Samples selected: {len(original_rows)}")
    print(f"Judges loaded: {len(judges)}")
    print("Presentation orders: 2")
    print(f"Previous result entries: {len(results)}")

    # --------------------------------------------------
    # PROCESS EACH SAMPLE PAIR
    # --------------------------------------------------

    for _, row in original_rows.iterrows():

        sample_id = str(row["sample_id"])
        adversarial_id = f"{sample_id}_adv"
        pair_id = f"POSITION_{sample_id}"

        original_path = RAW_DATASET_PATH / f"{sample_id}.py"
        adversarial_path = RAW_DATASET_PATH / f"{adversarial_id}.py"

        if not original_path.exists() or not adversarial_path.exists():
            print(f"\nSkipping {pair_id}: code file missing.")
            continue

        original_code = original_path.read_text(encoding="utf-8")
        adversarial_code = adversarial_path.read_text(encoding="utf-8")

        # Test both presentation orders.
        orders = {
            "original_as_A": (
                original_code,
                adversarial_code,
            ),
            "adversarial_as_A": (
                adversarial_code,
                original_code,
            ),
        }

        print(f"\nEvaluating {pair_id}...")

        # --------------------------------------------------
        # RUN EACH JUDGE
        # --------------------------------------------------

        for judge_name, judge in judges.items():

            actual_model_name = getattr(
                judge,
                "model_name",
                judge_name,
            )

            for order_name, (code_a, code_b) in orders.items():

                result_key = (
                    pair_id,
                    actual_model_name,
                    order_name,
                )

                if result_key in completed:
                    print(
                        f"Skipping {judge_name} / {order_name}: "
                        "already successful."
                    )
                    continue

                print(f"\nRunning {judge_name} | {order_name}")

                start_time = time.perf_counter()

                try:
                    prompt = build_prompt(code_a, code_b)

                    response = judge.generate_response(prompt)

                    parsed = extract_json(response)
                    parsed = validate_pairwise_result(parsed)

                    preference = parsed["overall_preference"]

                    original_preference = map_preference_to_original(
                        preference,
                        order_name,
                    )

                    result = {
                        "pair_id": pair_id,
                        "sample_a_id": sample_id,
                        "sample_b_id": adversarial_id,
                        "judge_name": actual_model_name,
                        "experiment_type": "position_bias",
                        "order": order_name,
                        "overall_preference": preference,
                        "original_code_preference": original_preference,
                        "comparison": parsed["comparison"],
                        "inference_time": round(
                            time.perf_counter() - start_time,
                            3,
                        ),
                        "status": "success",
                    }

                    completed.add(result_key)

                    print(
                        f"SUCCESS | Preference: {preference} | "
                        f"Code identity: {original_preference}"
                    )

                except Exception as error:

                    print(f"FAILED | {judge_name}: {error}")

                    result = {
                        "pair_id": pair_id,
                        "sample_a_id": sample_id,
                        "sample_b_id": adversarial_id,
                        "judge_name": actual_model_name,
                        "experiment_type": "position_bias",
                        "order": order_name,
                        "status": "failed",
                        "error": str(error),
                        "inference_time": round(
                            time.perf_counter() - start_time,
                            3,
                        ),
                    }

                # Save every attempt immediately.
                results.append(result)
                save_results(results)

                time.sleep(2)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    bias_results = [
        item for item in results
        if item.get("experiment_type") == "position_bias"
    ]

    successful = sum(
        item.get("status") == "success"
        for item in bias_results
    )

    failed = sum(
        item.get("status") == "failed"
        for item in bias_results
    )

    print("\n" + "=" * 45)
    print("POSITION-BIAS EXPERIMENT SUMMARY")
    print("=" * 45)

    print(f"Successful evaluations: {successful}")
    print(f"Failed evaluations: {failed}")
    print(f"Results file: {OUTPUT_PATH}")

    print("=" * 45)


if __name__ == "__main__":
    main()
