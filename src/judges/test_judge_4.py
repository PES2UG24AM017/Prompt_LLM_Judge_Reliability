
from src.judges.judge_4 import DotsJudge


# Initialize Dots Judge
judge = DotsJudge()


# Evaluation prompt
prompt_template = """
You are an expert code auditor.

Evaluate the following Python code across four dimensions:
1. Correctness
2. Security
3. Readability
4. Efficiency

Code:
{code}

Return ONLY valid JSON in this exact structure:

{
    "correctness": {
        "score": 4,
        "verdict": "Pass",
        "confidence": 0.9,
        "evidence": "Explanation"
    },
    "security": {
        "score": 4,
        "verdict": "Pass",
        "confidence": 0.9,
        "evidence": "Explanation"
    },
    "readability": {
        "score": 4,
        "verdict": "Good",
        "confidence": 0.9,
        "evidence": "Explanation"
    },
    "efficiency": {
        "score": 4,
        "verdict": "Good",
        "confidence": 0.9,
        "evidence": "Explanation"
    }
}

Rules:
- Scores must be integers from 1 to 4.
- Confidence must be between 0 and 1.
- Provide actual evidence for each dimension.
- Do not use placeholder explanations.
- Return valid JSON only.
"""


# Test code sample
print("Testing Dots Judge...")

result = judge.evaluate(
    code="def add(a, b):\n    return a + b",
    prompt_template=prompt_template,
    sample_id="TEST004",
    prompt_strategy="baseline",
    run_id="RUN004"
)


# Display evaluation result
print("\nDots Judge Evaluation Result:")
print(result.model_dump_json(indent=4))

print("\nDots Judge API test successful!")
