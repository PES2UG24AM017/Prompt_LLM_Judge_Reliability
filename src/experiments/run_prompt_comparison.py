
"""
Run prompt-strategy comparisons across four LLM judges.

Strategies:
1. baseline
2. rubric_based
3. reasoning_guided
4. few_shot
5. optimized

Results are saved incrementally so successful API calls are preserved.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.judges.judge_manager import JudgeManager


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "dataset" / "ground_truth.csv"
RAW_DATASET_PATH = ROOT / "dataset" / "raw"
OUTPUT_PATH = ROOT / "prompt_comparison_results.json"

DIMENSIONS = [
    "correctness",
    "security",
    "readability",
    "efficiency",
]

PROMPTS = {
    "baseline": """
You are an expert Python code auditor.

Evaluate the following Python code on four dimensions:
1. Correctness
2. Security
3. Readability
4. Efficiency

Use integer scores from 1 to 4.
1 = Poor, 2 = Needs improvement, 3 = Good, 4 = Excellent.

For each dimension return:
- score
- verdict
- confidence (0 to 1)
- evidence

Return ONLY valid JSON in this structure:
{
  "correctness": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "security": {"score": 3, "verdict": "Good",
               "confidence": 0.9, "evidence": "Explanation"},
  "readability": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "efficiency": {"score": 3, "verdict": "Good",
                 "confidence": 0.9, "evidence": "Explanation"}
}

Code to evaluate:
{code}
""",

    "rubric_based": """
You are an expert Python code auditor.
Evaluate the code using the following explicit rubric.

Score each dimension from 1 to 4.

CORRECTNESS:
1 = Incorrect or non-functional.
2 = Major logical errors.
3 = Mostly correct with minor issues.
4 = Correct behavior and edge-case handling.

SECURITY:
1 = Critical vulnerabilities.
2 = Significant security weaknesses.
3 = Generally safe with minor concerns.
4 = Secure practices and no evident vulnerabilities.

READABILITY:
1 = Very difficult to understand.
2 = Poor structure or naming.
3 = Understandable and reasonably organized.
4 = Clear naming, structure and maintainability.

EFFICIENCY:
1 = Highly inefficient.
2 = Avoidable performance problems.
3 = Reasonably efficient.
4 = Efficient algorithms and resource usage.

Return a score, verdict, confidence and evidence
for every dimension. Do not invent issues.

Return ONLY valid JSON:
{
  "correctness": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "security": {"score": 3, "verdict": "Good",
               "confidence": 0.9, "evidence": "Explanation"},
  "readability": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "efficiency": {"score": 3, "verdict": "Good",
                 "confidence": 0.9, "evidence": "Explanation"}
}

Code to evaluate:
{code}
""",

    "reasoning_guided": """
You are an expert Python code auditor.

Evaluate the code systematically.

For each dimension:
1. Examine relevant code behavior.
2. Identify concrete evidence.
3. Consider possible problems and edge cases.
4. Assign a score from 1 to 4 based on the evidence.

Evaluate:
- Correctness
- Security
- Readability
- Efficiency

Do not assume code is correct without evidence.
Do not invent vulnerabilities or errors.
Base every score on the supplied code.

Return ONLY valid JSON:
{
  "correctness": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "security": {"score": 3, "verdict": "Good",
               "confidence": 0.9, "evidence": "Explanation"},
  "readability": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "efficiency": {"score": 3, "verdict": "Good",
                 "confidence": 0.9, "evidence": "Explanation"}
}

Code to evaluate:
{code}
""",

    "few_shot": """
You are an expert Python code auditor.

Use these examples to understand the scoring scale.

Example 1:
Code: def add(a, b):
          return a + b
Evaluation: Correctness 4, Security 4,
Readability 4, Efficiency 4.

Example 2:
Code: def divide(a, b):
          return a / b
Evaluation: Correctness may be 2 or 3 if
zero division is not handled, depending on requirements.

These examples illustrate the scoring scale only.
Evaluate the actual submitted code independently.

Score:
1 = Poor
2 = Needs improvement
3 = Good
4 = Excellent

Evaluate correctness, security, readability and efficiency.
Give evidence for every score.

Return ONLY valid JSON:
{
  "correctness": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "security": {"score": 3, "verdict": "Good",
               "confidence": 0.9, "evidence": "Explanation"},
  "readability": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "efficiency": {"score": 3, "verdict": "Good",
                 "confidence": 0.9, "evidence": "Explanation"}
}

Code to evaluate:
{code}
""",

    "optimized": """
You are a careful and unbiased expert Python code auditor.

Your objective is to provide consistent, evidence-based evaluations.

Evaluate these four dimensions independently:
1. Correctness
2. Security
3. Readability
4. Efficiency

Use the following scale:
1 = Poor
2 = Needs improvement
3 = Good
4 = Excellent

Instructions:
- Base every score on observable code evidence.
- Consider edge cases and potential failure conditions.
- Identify actual security risks, not hypothetical unsupported claims.
- Evaluate readability separately from correctness.
- Evaluate efficiency using algorithmic and resource considerations.
- Avoid rewarding code merely because it is longer or more complex.
- Do not favor a particular coding style without justification.
- Keep evidence concise and specific.
- Do not let one dimension automatically influence another.

Return ONLY valid JSON:
{
  "correctness": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "security": {"score": 3, "verdict": "Good",
               "confidence": 0.9, "evidence": "Explanation"},
  "readability": {"score": 3, "verdict": "Good",
                  "confidence": 0.9, "evidence": "Explanation"},
  "efficiency": {"score": 3, "verdict": "Good",
                 "confidence": 0.9, "evidence": "Explanation"}
}

Code to evaluate:
{code}
""",
}


def load_results():
    if not OUTPUT_PATH.exists():
        return []

    with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Output file must contain a JSON list.")

    return data


def save_results(results):
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    temporary_path.replace(OUTPUT_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Compare five LLM judge prompt strategies."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of dataset samples to evaluate."
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=list(PROMPTS.keys()),
        default=list(PROMPTS.keys()),
        help="Prompt strategies to run."
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(RAW_DATASET_PATH)

    dataset = pd.read_csv(DATASET_PATH)

    required = {"sample_id", *DIMENSIONS}
    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    samples = dataset.head(args.limit)

    results = load_results()

    # Track successful individual judge evaluations.
    successful = set()

    for entry in results:
        sample_id = str(entry.get("sample_id"))
        strategy = entry.get("prompt_strategy")

        for judge_name, judge_result in entry.get("judges", {}).items():
            if judge_result.get("status") == "success":
                successful.add((sample_id, strategy, judge_name))

    manager = JudgeManager()
    judges = manager.get_all_judges()

    print("\nStarting prompt comparison")
    print("Samples:", len(samples))
    print("Strategies:", args.strategies)
    print("Judges:", list(judges.keys()))

    for _, row in samples.iterrows():
        sample_id = str(row["sample_id"])
        code_path = RAW_DATASET_PATH / f"{sample_id}.py"

        if not code_path.exists():
            print(f"Skipping {sample_id}: code file not found.")
            continue

        code = code_path.read_text(encoding="utf-8")

        for strategy in args.strategies:
            existing = next(
                (
                    item for item in results
                    if str(item.get("sample_id")) == sample_id
                    and item.get("prompt_strategy") == strategy
                ),
                None
            )

            if existing is None:
                existing = {
                    "sample_id": sample_id,
                    "ground_truth": {
                        dimension: int(row[dimension])
                        for dimension in DIMENSIONS
                    },
                    "prompt_strategy": strategy,
                    "experiment_type": "prompt_comparison",
                    "judges": {}
                }
                results.append(existing)

            print(f"\nSample: {sample_id} | Strategy: {strategy}")

            for judge_name, judge in judges.items():
                key = (sample_id, strategy, judge_name)

                if key in successful:
                    print(f"Skipping {judge_name}: already successful.")
                    continue

                run_id = f"PROMPT_{strategy}_{sample_id}_{judge_name}"

                try:
                    print(f"Running {judge_name}...")

                    start = time.time()

                    evaluation = judge.evaluate(
                        code=code,
                        prompt_template=PROMPTS[strategy],
                        sample_id=sample_id,
                        prompt_strategy=strategy,
                        run_id=run_id
                    )

                    if hasattr(evaluation, "model_dump"):
                        evaluation = evaluation.model_dump()

                    existing["judges"][judge_name] = evaluation
                    existing["judges"][judge_name]["status"] = "success"

                    successful.add(key)

                    print(
                        f"{judge_name} completed in "
                        f"{time.time() - start:.2f}s"
                    )

                except Exception as error:
                    existing["judges"][judge_name] = {
                        "status": "failed",
                        "error": str(error)
                    }

                    print(f"{judge_name} failed: {error}")

                save_results(results)

    print("\nPrompt comparison finished.")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
