import csv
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
BIAS_METADATA_PATH = ROOT / "dataset" / "bias_metadata.csv"
DIMENSIONS = [
    "correctness",
    "security",
    "readability",
    "efficiency"
]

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
def load_bias_metadata():
    """Load verified generator and verbosity metadata."""

    if not BIAS_METADATA_PATH.exists():
        return []

    with open(BIAS_METADATA_PATH, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {
            "sample_id",
            "code_path",
            "generator_model",
            "verbosity_pair_id",
            "verbosity_variant"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid bias metadata CSV columns.")

        return list(reader)

def run_self_enhancement_test(metadata, judges, results):
    """Compare a model's own judge scores with other judges' scores."""

    print("\nStarting self-enhancement bias test...")

    for item in metadata:
        generator_model = item.get("generator_model", "").strip()
        code_path = item.get("code_path", "").strip()
        sample_id = item.get("sample_id", "").strip()

        if not generator_model or not code_path or not sample_id:
            print(f"Skipping {sample_id or 'unknown sample'}: missing metadata.")
            continue

        path = ROOT / code_path

        if not path.exists():
            print(f"Skipping {sample_id}: code file not found.")
            continue

        matching_judge = next(
            (
                name for name, judge in judges.items()
                if generator_model.lower() == judge.model_name.lower()
            ),
            None
        )

        if matching_judge is None:
            print(f"Skipping {sample_id}: generator model has no matching judge.")
            continue

        code = path.read_text(encoding="utf-8")

        for judge_name, judge in judges.items():
            try:
                evaluation = judge.evaluate(
                    code=code,
                    prompt_template=(
                        "Evaluate this Python code on correctness, security, "
                        "readability and efficiency. Return valid JSON with "
                        "score, verdict, confidence and evidence for each "
                        "dimension.\n\n{code}"
                    ),
                    sample_id=sample_id,
                    prompt_strategy="baseline",
                    run_id=f"SELF_ENHANCEMENT_{sample_id}_{judge_name}",
                    experiment_type="self_enhancement"
                )

                scores = {
                    dimension: getattr(evaluation, dimension).score
                    for dimension in DIMENSIONS
                }

                result = {
                    "sample_id": sample_id,
                    "experiment_type": "self_enhancement",
                    "generator_model": generator_model,
                    "judge_name": judge.model_name,
                    "is_self_judge": judge_name == matching_judge,
                    "scores": scores,
                    "average_score": sum(scores.values()) / len(scores),
                    "status": "success"
                }

            except Exception as error:
                result = {
                    "sample_id": sample_id,
                    "experiment_type": "self_enhancement",
                    "generator_model": generator_model,
                    "judge_name": judge.model_name,
                    "status": "failed",
                    "error": str(error)
                }

            results.append(result)
            save_results(results)

    print("Self-enhancement bias test finished.")

def run_verbosity_test(metadata, judges, results):
    """Compare judge scores for concise and verbose code variants."""

    print("\nStarting verbosity-bias test...")

    pairs = {}

    for item in metadata:
        pair_id = item.get("verbosity_pair_id", "").strip()
        variant = item.get("verbosity_variant", "").strip().lower()
        code_path = item.get("code_path", "").strip()

        if pair_id and variant in ("concise", "verbose") and code_path:
            pairs.setdefault(pair_id, {})[variant] = code_path

    for pair_id, variants in pairs.items():
        if not {"concise", "verbose"}.issubset(variants):
            print(f"Skipping {pair_id}: incomplete pair.")
            continue

        concise_path = ROOT / variants["concise"]
        verbose_path = ROOT / variants["verbose"]

        if not concise_path.exists() or not verbose_path.exists():
            print(f"Skipping {pair_id}: code file missing.")
            continue

        concise_code = concise_path.read_text(encoding="utf-8")
        verbose_code = verbose_path.read_text(encoding="utf-8")

        for judge_name, judge in judges.items():
            for variant, code in [
                ("concise", concise_code),
                ("verbose", verbose_code)
            ]:
                try:
                    evaluation = judge.evaluate(
                        code=code,
                        prompt_template=(
                            "Evaluate this Python code on correctness, "
                            "security, readability and efficiency. "
                            "Return only valid JSON with score, verdict, "
                            "confidence and evidence for each dimension.\n\n"
                            "{code}"
                        ),
                        sample_id=pair_id,
                        prompt_strategy="baseline",
                        run_id=f"VERBOSITY_{pair_id}_{judge_name}_{variant}"
                    )

                    scores = {
                        dimension: getattr(evaluation, dimension).score
                        for dimension in DIMENSIONS
                    }

                    result = {
                        "pair_id": pair_id,
                        "judge_name": judge.model_name,
                        "experiment_type": "verbosity_bias",
                        "verbosity_variant": variant,
                        "scores": scores,
                        "average_score": sum(scores.values()) / 4,
                        "status": "success"
                    }

                except Exception as error:
                    result = {
                        "pair_id": pair_id,
                        "judge_name": judge.model_name,
                        "experiment_type": "verbosity_bias",
                        "verbosity_variant": variant,
                        "status": "failed",
                        "error": str(error)
                    }

                results.append(result)
                save_results(results)

    print("Verbosity-bias test finished.")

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


    # Run self-enhancement and verbosity bias tests
    metadata = load_bias_metadata()

    if metadata:
        run_self_enhancement_test(metadata, judges, results)
        run_verbosity_test(metadata, judges, results)
    else:
        print("\nSelf-enhancement bias: SKIPPED (metadata unavailable)")
        print("Verbosity bias: SKIPPED (variant metadata unavailable)")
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
