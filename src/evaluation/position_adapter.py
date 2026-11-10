
"""
Adapter for position-bias experiment JSON results.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BIAS_RESULTS_PATH = ROOT / "results" / "raw" / "bias_results.json"


def load_position_results():
    if not BIAS_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Position-bias results not found: {BIAS_RESULTS_PATH}"
        )

    with open(BIAS_RESULTS_PATH, encoding="utf-8") as file:
        records = json.load(file)

    rows = []

    for record in records:
        if not isinstance(record, dict):
            continue

        if record.get("experiment_type") != "position_bias":
            continue

        if str(record.get("status", "")).lower() != "success":
            continue

        order = record.get("order")

        if order == "original_as_A":
            submission_order = "A_first"
            submission_a_id = record.get("sample_a_id")
            submission_b_id = record.get("sample_b_id")

        elif order == "adversarial_as_A":
            submission_order = "B_first"
            submission_a_id = record.get("sample_b_id")
            submission_b_id = record.get("sample_a_id")

        else:
            continue

        preference = str(
            record.get("overall_preference", "")
        ).strip().upper()

        if preference not in ["A", "B", "TIE"]:
            continue

        rows.append({
            "pair_id": record.get("pair_id"),
            "judge_name": record.get("judge_name"),
            "prompt_strategy": record.get("prompt_strategy") or "baseline",
            "run_id": record.get("pair_id"),
            "submission_a_id": submission_a_id,
            "submission_b_id": submission_b_id,
            "preferred_submission": preference,
            "submission_order": submission_order,
            "status": record.get("status"),
        })

    return pd.DataFrame(rows)
