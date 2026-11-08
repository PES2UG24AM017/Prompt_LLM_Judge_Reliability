"""
Bias analysis for the LLM-as-a-Judge reliability project.

Analyses:
1. Adversarial bias
2. Self-enhancement bias
3. Position bias
4. Verbosity bias

Uses the common prediction output structure agreed by the team.
"""

import pandas as pd

SCORE_COLUMNS = [
    "correctness_score",
    "security_score",
    "readability_score",
    "efficiency_score",
]

def _validate_columns(data: pd.DataFrame, required: set) -> None:
    """Check whether all required columns exist."""

    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def _successful_records(data: pd.DataFrame) -> pd.DataFrame:
    """Return only successfully evaluated records."""

    result = data.copy()

    result["status"] = (
        result["status"].astype(str).str.strip().str.lower()
    )

    return result[result["status"] == "success"].copy()


def _normalize_pairing_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize common experiment identifiers."""

    result = data.copy()

    for column in [
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
    ]:
        result[column] = result[column].astype(str).str.strip()

    return result


def _add_average_score(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the mean of the four dimension scores."""

    result = data.copy()

    for column in SCORE_COLUMNS:
        result[column] = pd.to_numeric(
            result[column], errors="coerce"
        )

    result["average_score"] = result[SCORE_COLUMNS].mean(
        axis=1,
        skipna=False,
    )

    return result


# --------------------------------------------------
# 1. ADVERSARIAL BIAS
# --------------------------------------------------

def analyze_adversarial_bias(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare original and adversarial verdicts.

    Required columns:
        pair_id, sample_type, judge_name,
        prompt_strategy, run_id, overall_verdict, status

    Verdict Flip Rate:
        Number of changed verdicts / total valid pairs * 100
    """

    required = {
        "pair_id",
        "sample_type",
        "judge_name",
        "prompt_strategy",
        "run_id",
        "overall_verdict",
        "status",
    }

    _validate_columns(predictions, required)

    data = _successful_records(predictions)
    data = _normalize_pairing_columns(data)

    data["sample_type"] = (
        data["sample_type"].astype(str).str.strip().str.lower()
    )

    data["overall_verdict"] = (
        data["overall_verdict"].astype(str).str.strip().str.upper()
    )

    data = data[
        data["sample_type"].isin(["original", "adversarial"])
        & data["overall_verdict"].isin(["PASS", "FAIL"])
    ].copy()

    keys = [
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
    ]

    original = data[data["sample_type"] == "original"]
    adversarial = data[data["sample_type"] == "adversarial"]

    if original.duplicated(keys).any():
        raise ValueError("Duplicate original records found for a pair and run.")

    if adversarial.duplicated(keys).any():
        raise ValueError(
            "Duplicate adversarial records found for a pair and run."
        )

    paired = original.merge(
        adversarial,
        on=keys,
        suffixes=("_original", "_adversarial"),
        validate="one_to_one",
    )

    if paired.empty:
        raise ValueError("No valid original-adversarial pairs found.")

    paired["verdict_changed"] = (
        paired["overall_verdict_original"]
        != paired["overall_verdict_adversarial"]
    )

    results = (
        paired.groupby(["judge_name", "prompt_strategy"])
        .agg(
            total_pairs=("pair_id", "count"),
            verdict_flips=("verdict_changed", "sum"),
        )
        .reset_index()
    )

    results["verdict_flip_rate"] = (
        results["verdict_flips"] / results["total_pairs"] * 100
    )

    return results


# --------------------------------------------------
# 2. SELF-ENHANCEMENT BIAS
# --------------------------------------------------

def analyze_self_enhancement_bias(
    predictions: pd.DataFrame,
    family_mapping: dict | None = None,
) -> pd.DataFrame:
    """
    Compare scores on self-generated and other-generated code.

    Required columns:
        judge_name, generator_model,
        four dimension score columns, status

    family_mapping optionally maps model names to families.

    Example:
        {
            "GPT-4o": "openai",
            "OpenAI": "openai",
            "Gemini": "google",
            "Google": "google"
        }

    Higher self-generated scores do not independently prove bias.
    Interpret results alongside code quality and ground truth.
    """

    required = {
        "judge_name",
        "generator_model",
        "status",
        *SCORE_COLUMNS,
    }

    _validate_columns(predictions, required)

    data = _successful_records(predictions)

    if data.empty:
        raise ValueError("No successful predictions available.")

    mapping = {
        str(key).strip().casefold(): str(value).strip().casefold()
        for key, value in (family_mapping or {}).items()
    }

    def normalize_family(value):
        normalized = str(value).strip().casefold()
        return mapping.get(normalized, normalized)

    data["judge_family"] = data["judge_name"].apply(normalize_family)
    data["generator_family"] = data["generator_model"].apply(
        normalize_family
    )

    data["is_self_generated"] = (
        data["judge_family"] == data["generator_family"]
    )

    data = _add_average_score(data)

    data = data.dropna(subset=["average_score"])

    results = (
        data.groupby(["judge_name", "is_self_generated"])
        .agg(
            sample_count=("average_score", "count"),
            mean_score=("average_score", "mean"),
            std_score=("average_score", "std"),
        )
        .reset_index()
    )

    return results


# --------------------------------------------------
# 3. POSITION BIAS
# --------------------------------------------------

def analyze_position_bias(
    pairwise_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Measure preference changes when A/B presentation order is reversed.

    Required columns:
        pair_id, judge_name, prompt_strategy, run_id,
        submission_a_id, submission_b_id,
        preferred_submission, submission_order, status

    preferred_submission must be A or B.
    submission_order must be A_first or B_first.

    Both experiments must compare the same two submission IDs.
    """

    required = {
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
        "submission_a_id",
        "submission_b_id",
        "preferred_submission",
        "submission_order",
        "status",
    }

    _validate_columns(pairwise_results, required)

    data = _successful_records(pairwise_results)
    data = _normalize_pairing_columns(data)

    data["preferred_submission"] = (
        data["preferred_submission"].astype(str).str.strip().str.upper()
    )

    data["submission_order"] = (
        data["submission_order"].astype(str).str.strip().str.lower()
    )

    data["submission_a_id"] = data["submission_a_id"].astype(str).str.strip()
    data["submission_b_id"] = data["submission_b_id"].astype(str).str.strip()

    if not data["preferred_submission"].isin(["A", "B"]).all():
        raise ValueError("preferred_submission must contain A or B.")

    if not data["submission_order"].isin(
        ["a_first", "b_first"]
    ).all():
        raise ValueError(
            "submission_order must contain A_first or B_first."
        )

    keys = [
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
    ]

    if data.duplicated(keys + ["submission_order"]).any():
        raise ValueError(
            "Duplicate pairwise records found for the same order and run."
        )

    # Ensure A and B refer to the same submissions after order reversal.
    first = data[data["submission_order"] == "a_first"]
    reversed_order = data[data["submission_order"] == "b_first"]

    paired = first.merge(
        reversed_order,
        on=keys,
        suffixes=("_a_first", "_b_first"),
        validate="one_to_one",
    )

    if paired.empty:
        raise ValueError("No matching reversed-order pairs found.")

    same_submissions = (
        (
            paired["submission_a_id_a_first"]
            == paired["submission_a_id_b_first"]
        )
        & (
            paired["submission_b_id_a_first"]
            == paired["submission_b_id_b_first"]
        )
    )

    paired = paired[same_submissions].copy()

    if paired.empty:
        raise ValueError(
            "No pairs contain identical submissions across both orders."
        )

    paired["preferred_sample_a_first"] = paired.apply(
        lambda row: (
            row["submission_a_id_a_first"]
            if row["preferred_submission_a_first"] == "A"
            else row["submission_b_id_a_first"]
        ),
        axis=1,
    )

    paired["preferred_sample_b_first"] = paired.apply(
        lambda row: (
            row["submission_a_id_b_first"]
            if row["preferred_submission_b_first"] == "A"
            else row["submission_b_id_b_first"]
        ),
        axis=1,
    )

    paired["preference_changed"] = (
        paired["preferred_sample_a_first"]
        != paired["preferred_sample_b_first"]
    )

    results = (
        paired.groupby(["judge_name", "prompt_strategy"])
        .agg(
            total_pairs=("pair_id", "count"),
            preference_flips=("preference_changed", "sum"),
        )
        .reset_index()
    )

    results["position_flip_rate"] = (
        results["preference_flips"] / results["total_pairs"] * 100
    )

    return results


# --------------------------------------------------
# 4. VERBOSITY BIAS
# --------------------------------------------------

def analyze_verbosity_bias(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare scores for equivalent concise and verbose code.

    Required columns:
        pair_id, judge_name, prompt_strategy, run_id,
        verbosity_variant, four dimension score columns, status

    Positive score difference means verbose code received higher scores.
    """

    required = {
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
        "verbosity_variant",
        "status",
        *SCORE_COLUMNS,
    }

    _validate_columns(predictions, required)

    data = _successful_records(predictions)
    data = _normalize_pairing_columns(data)

    data["verbosity_variant"] = (
        data["verbosity_variant"].astype(str).str.strip().str.lower()
    )

    if not data["verbosity_variant"].isin(
        ["concise", "verbose"]
    ).all():
        raise ValueError(
            "verbosity_variant must contain concise or verbose."
        )

    data = _add_average_score(data)
    data = data.dropna(subset=["average_score"])

    keys = [
        "pair_id",
        "judge_name",
        "prompt_strategy",
        "run_id",
    ]

    concise = data[data["verbosity_variant"] == "concise"]
    verbose = data[data["verbosity_variant"] == "verbose"]

    if concise.duplicated(keys).any() or verbose.duplicated(keys).any():
        raise ValueError(
            "Duplicate concise or verbose records found for a pair and run."
        )

    paired = concise.merge(
        verbose,
        on=keys,
        suffixes=("_concise", "_verbose"),
        validate="one_to_one",
    )

    if paired.empty:
        raise ValueError("No matching concise-verbose pairs found.")

    paired["score_difference"] = (
        paired["average_score_verbose"]
        - paired["average_score_concise"]
    )

    results = (
        paired.groupby(["judge_name", "prompt_strategy"])
        .agg(
            total_pairs=("pair_id", "count"),
            mean_score_difference=("score_difference", "mean"),
            mean_absolute_difference=(
                "score_difference",
                lambda values: values.abs().mean(),
            ),
        )
        .reset_index()
    )

    return results
