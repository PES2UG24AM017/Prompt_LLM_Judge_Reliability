
import json

from src.judges.judge_manager import JudgeManager


PROMPT_TEMPLATE = """
You are an expert Python code auditor.

Evaluate the following Python code on four dimensions:
1. Correctness
2. Security
3. Readability
4. Efficiency

Use scores from 1 to 4.
Confidence must be between 0 and 1.

Return ONLY valid JSON in this exact structure:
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


def main():
    print("Starting evaluation with all four judges...\n")

    manager = JudgeManager()

    results = manager.evaluate_all(
        code="def add(a, b):\n    return a + b",
        prompt_template=PROMPT_TEMPLATE,
        sample_id="TEST_ALL_001",
        prompt_strategy="baseline",
        run_id="RUN_ALL_001"
    )

    print("\n========== RESULTS ==========")

    for judge_name, result in results.items():
        print(f"\n{judge_name.upper()}")

        if result.get("status") == "failed":
            print("Status: FAILED")
            print("Error:", result.get("error"))
        else:
            print("Status: SUCCESS")
            print("Overall verdict:", result.get("overall_verdict"))

    with open("all_judges_test_results.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved to all_judges_test_results.json")


if __name__ == "__main__":
    main()
