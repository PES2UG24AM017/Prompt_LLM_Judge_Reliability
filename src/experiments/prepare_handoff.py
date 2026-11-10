
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "handoff"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Recover sample types from verified ground-truth labels
df = pd.read_csv(ROOT / "dataset" / "ground_truth.csv")

sample_types = {
    str(row["sample_id"]): (
        "adversarial" if bool(row["is_adversarial"]) else "original"
    )
    for _, row in df.iterrows()
}

files = [
    "pointwise_results.json",
    "pairwise_results.json",
    "prompt_comparison_results.json",
    "bias_results.json",
]

def enrich(obj):
    if isinstance(obj, list):
        return [enrich(item) for item in obj]

    if not isinstance(obj, dict):
        return obj

    result = {key: enrich(value) for key, value in obj.items()}

    sample_id = result.get("sample_id")
    if sample_id is not None:
        result["sample_type"] = sample_types.get(
            str(sample_id), "unknown"
        )

    # Do not invent generator-model attribution.
    result.setdefault("generator_model", None)

    # Pairwise and bias records can have two submissions.
    for field in ("sample_a_id", "sample_b_id"):
        sid = result.get(field)
        if sid is not None:
            result[field.replace("_id", "_type")] = sample_types.get(
                str(sid), "unknown"
            )

    return result


for filename in files:
    source = ROOT / filename

    if not source.exists():
        print("Missing:", filename)
        continue

    with source.open() as f:
        original = json.load(f)

    updated = enrich(original)

    destination = OUTPUT / filename
    with destination.open("w") as f:
        json.dump(updated, f, indent=2)

    print("Created:", destination.name)

print("\nHandoff metadata enrichment completed.")
print("Original result files were not modified.")
