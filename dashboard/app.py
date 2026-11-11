
from pathlib import Path
import json

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PATHS AND PAGE CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "handoff"
PROCESSED_DIR = RESULTS_DIR / "processed"
FIGURES_DIR = RESULTS_DIR / "figures"

st.set_page_config(
    page_title="LLM Judge Reliability Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("LLM-as-a-Judge Reliability Dashboard")
st.caption(
    "Evaluation of LLM judges for automated code auditing"
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_json(path):
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def show_dataframe(data):
    if data is not None and not data.empty:
        st.dataframe(data, use_container_width=True)
    else:
        st.info("No data available for this section.")


def show_missing_message(message):
    st.info(message)


def successful_records(data):
    if data is None or data.empty or "status" not in data.columns:
        return pd.DataFrame()

    return data[
        data["status"].astype(str).str.lower().str.strip()
        == "success"
    ].copy()


def show_saved_figures(names):
    available = [
        FIGURES_DIR / name
        for name in names
        if (FIGURES_DIR / name).exists()
    ]

    if not available:
        show_missing_message("No generated visualizations available.")
        return

    for path in available:
        st.subheader(path.stem.replace("_", " ").title())
        st.image(str(path), use_container_width=True)


def load_pairwise_successes():
    raw = load_json(RAW_DIR / "pairwise_results.json")

    if raw is None:
        return pd.DataFrame()

    records = raw if isinstance(raw, list) else raw.get("results", [])

    if not isinstance(records, list):
        return pd.DataFrame()

    successful = []

    for record in records:
        if not isinstance(record, dict):
            continue

        if str(record.get("status", "")).lower() != "success":
            continue

        successful.append(record)

    return pd.json_normalize(successful) if successful else pd.DataFrame()

def load_bias_results():
    raw = load_json(RAW_DIR / "bias_results.json")

    if not isinstance(raw, list):
        return pd.DataFrame()

    records = [
        record for record in raw
        if isinstance(record, dict)
        and record.get("status") == "success"
    ]

    return pd.json_normalize(records) if records else pd.DataFrame()


def build_position_bias_summary(data):
    if data.empty:
        return pd.DataFrame()

    position_data = data[
        data["experiment_type"] == "position_bias"
    ].copy()

    if position_data.empty:
        return pd.DataFrame()

    position_data["judge_alias"] = (
        position_data["judge_name"].map(
            lambda name: {
                "nvidia/nemotron-3-ultra-550b-a55b:free": "nemotron",
                "openai/gpt-oss-120b": "groq_gpt_oss",
                "nvidia/nemotron-3.5-lightning:free": "nemotron_lightning",
                "dots-studio/dots-3-note-preview:free": "dots",
            }.get(name, name)
        )
    )

    return (
        position_data.groupby(
            ["judge_alias", "order", "overall_preference"],
            dropna=False,
        )
        .size()
        .reset_index(name="evaluation_count")
    )

# --------------------------------------------------
# LOAD ACTUAL EXPERIMENT DATA
# --------------------------------------------------

pointwise = load_csv(
    PROCESSED_DIR / "pointwise_predictions.csv"
)

prompt_comparison = load_csv(
    PROCESSED_DIR / "prompt_comparison_predictions.csv"
)

metrics = load_csv(
    RESULTS_DIR / "metrics.csv"
)

bias_results = load_bias_results()
position = build_position_bias_summary(bias_results)

adversarial = pd.DataFrame()

pointwise_success = successful_records(pointwise)
prompt_success = successful_records(prompt_comparison)
pairwise_success = load_pairwise_successes()

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

sections = [
    "Project Overview",
    "Code Evaluation Results",
    "Pointwise Evaluation",
    "Pairwise Comparison",
    "LLM Judge Comparison",
    "Prompt Strategy Comparison",
    "Human vs LLM Agreement",
    "Bias Analysis",
    "Metrics and Visualizations",
]

selected = st.sidebar.radio(
    "Navigate Dashboard",
    sections,
)

st.sidebar.divider()
st.sidebar.caption("LLM Judge Reliability Project")


# --------------------------------------------------
# 1. PROJECT OVERVIEW
# --------------------------------------------------

if selected == "Project Overview":

    st.header("Project Overview")

    st.markdown(
        """
        This project evaluates the reliability of LLM-based judges
        for automated code auditing.

        The experiments investigate:

        - Pointwise code evaluation
        - Pairwise code comparison
        - Judge-to-judge differences
        - Prompt strategy effectiveness
        - Human-LLM agreement
        - Adversarial and position bias
        """
    )

    total_attempts = (
        len(pointwise) if pointwise is not None else 0
    )

    successful_count = len(pointwise_success)

    failed_count = total_attempts - successful_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Pointwise Attempts", total_attempts)
    col2.metric("Successful Evaluations", successful_count)
    col3.metric("Failed Evaluations", failed_count)

    st.subheader("Experiment Data Sources")

    source_status = pd.DataFrame({
        "Data Source": [
            "Pointwise Predictions",
            "Prompt Comparison Predictions",
            "Pairwise Experiment",
            "Evaluation Metrics",
            "Adversarial Bias",
            "Position Bias",
        ],
        "Available": [
            pointwise is not None,
            prompt_comparison is not None,
            (RAW_DIR / "pairwise_results.json").exists(),
            metrics is not None,
            adversarial is not None and not adversarial.empty,
            not position.empty,
        ],
    })

    show_dataframe(source_status)


# --------------------------------------------------
# 2. CODE EVALUATION RESULTS
# --------------------------------------------------

elif selected == "Code Evaluation Results":

    st.header("Code Evaluation Results")

    if pointwise is None:
        show_missing_message("Pointwise prediction data not found.")
    else:
        st.subheader("Evaluation Status")

        if "status" in pointwise.columns:
            status_counts = (
                pointwise["status"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Count")
            )

            show_dataframe(status_counts)

        st.subheader("Successful Evaluations")
        show_dataframe(pointwise_success)

        if "overall_verdict" in pointwise_success.columns:
            st.subheader("Overall Verdict Distribution")

            verdict_counts = (
                pointwise_success["overall_verdict"]
                .value_counts()
                .rename_axis("Verdict")
                .reset_index(name="Count")
            )

            show_dataframe(verdict_counts)


# --------------------------------------------------
# 3. POINTWISE EVALUATION
# --------------------------------------------------

elif selected == "Pointwise Evaluation":

    st.header("Pointwise Evaluation")

    if pointwise_success.empty:
        show_missing_message(
            "No successful pointwise evaluations are available."
        )
    else:
        st.write(
            f"Successful pointwise evaluations: "
            f"{len(pointwise_success)}"
        )

        if "judge_name" in pointwise_success.columns:
            st.subheader("Evaluations by Judge")

            judge_counts = (
                pointwise_success["judge_name"]
                .value_counts()
                .rename_axis("Judge Alias")
                .reset_index(name="Successful Evaluations")
            )

            show_dataframe(judge_counts)

        st.subheader("Pointwise Prediction Records")
        show_dataframe(pointwise_success)


# --------------------------------------------------
# 4. PAIRWISE COMPARISON
# --------------------------------------------------

elif selected == "Pairwise Comparison":

    st.header("Pairwise Comparison")

    st.caption(
        "Pairwise results are loaded from the raw experiment JSON."
    )

    if pairwise_success.empty:
        show_missing_message(
            "No successful pairwise comparison records found."
        )
    else:
        st.metric(
            "Successful Pairwise Comparisons",
            len(pairwise_success),
        )

        show_dataframe(pairwise_success)

        st.warning(
            "The current pairwise experiment contains comparisons "
            "for the same original/adversarial sample pair. "
            "It does not contain reversed presentation-order pairs, "
            "so it cannot establish position bias."
        )


# --------------------------------------------------
# 5. LLM JUDGE COMPARISON
# --------------------------------------------------

elif selected == "LLM Judge Comparison":

    st.header("LLM Judge Comparison")

    if pointwise_success.empty:
        show_missing_message("No successful judge results available.")
    else:
        st.subheader("Successful Evaluations by Judge")

        if "judge_name" in pointwise_success.columns:
            judge_summary = (
                pointwise_success.groupby("judge_name")
                .size()
                .reset_index(name="Successful Evaluations")
            )

            show_dataframe(judge_summary)

        st.subheader("Model Comparison Visualization")

        show_saved_figures([
            "model_comparison.png",
            "dimension_scores.png",
        ])

        st.caption(
            "Judge names represent experiment aliases. "
            "Different aliases should not automatically be treated "
            "as independent underlying models."
        )


# --------------------------------------------------
# 6. PROMPT STRATEGY COMPARISON
# --------------------------------------------------

elif selected == "Prompt Strategy Comparison":

    st.header("Prompt Strategy Comparison")

    if prompt_success.empty:
        show_missing_message(
            "No successful prompt comparison records available."
        )
    else:
        st.metric(
            "Successful Prompt Evaluations",
            len(prompt_success),
        )

        if "prompt_strategy" in prompt_success.columns:
            strategy_summary = (
                prompt_success.groupby("prompt_strategy")
                .size()
                .reset_index(name="Successful Evaluations")
            )

            st.subheader("Evaluations by Prompt Strategy")
            show_dataframe(strategy_summary)

        st.subheader("Prompt Strategy Visualization")

        show_saved_figures([
            "prompt_strategy_comparison.png",
        ])

        st.warning(
            "The current prompt comparison experiment uses only "
            "sample S001 across the strategies. Results are exploratory "
            "and are not sufficient to establish general superiority."
        )


# --------------------------------------------------
# 7. HUMAN VS LLM AGREEMENT
# --------------------------------------------------

elif selected == "Human vs LLM Agreement":

    st.header("Human vs LLM Agreement")

    if metrics is None:
        show_missing_message("Evaluation metrics file not found.")
    else:
        if "reference_type" in metrics.columns:
            human_metrics = metrics[
                metrics["reference_type"] == "human"
            ]

            ground_truth_metrics = metrics[
                metrics["reference_type"] == "ground_truth"
            ]
        else:
            human_metrics = pd.DataFrame()
            ground_truth_metrics = metrics

        st.subheader("Human vs LLM")

        show_dataframe(human_metrics)

        st.subheader("Ground Truth vs LLM")

        show_dataframe(ground_truth_metrics)

        st.subheader("Agreement Visualizations")

        show_saved_figures([
            "cohens_kappa.png",
            "rmse_comparison.png",
            "human_llm_agreement.png",
        ])

        st.warning(
            "Human agreement uses one human reviewer and limited "
            "overlap between human annotations and successful LLM "
            "predictions. Cohen's Kappa may be undefined for some "
            "constant or degenerate score distributions; NaN is not "
            "a zero agreement score."
        )


# --------------------------------------------------
# 8. BIAS ANALYSIS
# --------------------------------------------------

elif selected == "Bias Analysis":

    st.header("Bias Analysis")

    st.subheader("Adversarial Bias")

    st.info(
        "A separate adversarial-bias summary is not currently "
        "available. The existing bias JSON contains position-bias "
        "comparisons only."
    )

    st.subheader("Position Bias")

    if position.empty:
        show_missing_message(
            "No successful position-bias evaluations available."
        )
    else:
        st.success(
            f"{len(bias_results)} successful bias records loaded."
        )

        st.markdown(
            "The following table shows each judge's preference "
            "under both presentation orders."
        )

        show_dataframe(position)

        st.subheader("Presentation Order Analysis")

        for judge in position["judge_alias"].unique():
            judge_data = position[
                position["judge_alias"] == judge
            ]

            st.markdown(f"**{judge}**")
            show_dataframe(judge_data)

    st.subheader("Other Bias Experiments")

    st.info(
        "Self-enhancement bias was not evaluated because "
        "generator-model attribution is unavailable. "
        "The existing implementation is retained, but no "
        "experimental results are available."
    )

    st.info(
        "Verbosity bias was not evaluated because validated "
        "concise/verbose sample pairs are unavailable."
    )

    st.caption(
        "These are limitations of the current experiments, "
        "not evidence that the corresponding biases are absent."
    )


# --------------------------------------------------
# 9. METRICS AND VISUALIZATIONS
# --------------------------------------------------

elif selected == "Metrics and Visualizations":

    st.header("Metrics and Visualizations")

    st.subheader("Evaluation Metrics")

    if metrics is None:
        show_missing_message("Metrics file not found.")
    else:
        show_dataframe(metrics)

    st.subheader("Adversarial Verdict Flip Rate")

    if adversarial is not None and not adversarial.empty:
        show_dataframe(adversarial)
    else:
        st.info(
            "Adversarial verdict flip rate is unavailable "
            "because validated matched-pair results are missing."
        )

    st.subheader("Generated Visualizations")

    show_saved_figures([
        "cohens_kappa.png",
        "rmse_comparison.png",
        "verdict_flip_rate.png",
        "position_bias.png",
        "model_comparison.png",
        "prompt_strategy_comparison.png",
        "human_llm_agreement.png",
        "dimension_scores.png",
    ])
