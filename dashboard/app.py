"""
Interactive dashboard for the LLM-as-a-Judge Reliability project.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
BIAS_DIR = RESULTS_DIR / "bias"

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="LLM Judge Reliability Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("LLM-as-a-Judge Reliability Dashboard")
st.caption(
    "Evaluating agreement, scoring reliability and bias "
    "across LLM judges and prompt strategies."
)


# --------------------------------------------------
# DATA LOADING FUNCTIONS
# --------------------------------------------------

def load_csv(filename, folder=RESULTS_DIR):
    """Load a CSV file if it exists."""

    path = folder / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read {filename}: {error}")
        return None


def load_agreement():
    """Load agreement metrics, supporting both filenames."""

    for filename in ["metrics.csv", "agreement_metrics.csv"]:
        data = load_csv(filename)
        if data is not None:
            return data

    return None


def show_dataframe(data):
    """Display a dataframe safely."""

    if data is None or data.empty:
        st.info("No records are available.")
    else:
        st.dataframe(data, use_container_width=True)


def show_missing_message(filename):
    """Display a consistent missing-file message."""

    st.info(
        f"{filename} is not available yet. "
        "Results will appear after the experiment data is integrated."
    )


def show_dimension_charts(data):
    """Display score charts when dimension columns exist."""

    dimensions = [
        "correctness_score",
        "security_score",
        "readability_score",
        "efficiency_score",
    ]

    available = [col for col in dimensions if col in data.columns]

    if not available:
        st.info("Dimension score columns are not available.")
        return

    chart_data = data[available].mean().rename(
        lambda name: name.replace("_score", "").title()
    )

    st.bar_chart(chart_data)


def show_saved_figures():
    """Display generated PNG visualizations."""

    if not FIGURES_DIR.exists():
        st.info("No saved visualizations are available yet.")
        return

    figures = sorted(FIGURES_DIR.glob("*.png"))

    if not figures:
        st.info("No graphs have been generated yet.")
        return

    for figure in figures:
        st.subheader(figure.stem.replace("_", " ").title())
        st.image(str(figure), use_container_width=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.header("Dashboard Navigation")

section = st.sidebar.radio(
    "Select a section",
    [
        "Project Overview",
        "Code Evaluation Results",
        "Pointwise Evaluation",
        "Pairwise Comparison",
        "LLM Judge Comparison",
        "Prompt Strategy Comparison",
        "Human vs LLM Agreement",
        "Bias Analysis",
        "Metrics and Visualizations",
    ],
)


# --------------------------------------------------
# 1. PROJECT OVERVIEW
# --------------------------------------------------

if section == "Project Overview":

    st.header("Project Overview")

    st.markdown(
        """
        This project evaluates the reliability of Large Language
        Models when used as automated code judges.

        The evaluation focuses on four dimensions:

        - Correctness
        - Security
        - Readability
        - Efficiency

        It also investigates adversarial, self-enhancement,
        position and verbosity biases.
        """
    )

    predictions = load_csv("predictions.csv")
    agreement = load_agreement()

    col1, col2, col3 = st.columns(3)

    if predictions is not None:
        col1.metric("Total Predictions", len(predictions))

        if "judge_name" in predictions.columns:
            col2.metric(
                "Number of Judges",
                predictions["judge_name"].nunique(),
            )

        if "prompt_strategy" in predictions.columns:
            col3.metric(
                "Prompt Strategies",
                predictions["prompt_strategy"].nunique(),
            )
    else:
        col1.metric("Total Predictions", "Pending")
        col2.metric("Number of Judges", "Pending")
        col3.metric("Prompt Strategies", "Pending")

    st.subheader("Agreement Results")

    if agreement is None:
        show_missing_message("metrics.csv")
    else:
        show_dataframe(agreement)

    st.subheader("Project Data Status")

    for filename in [
        "predictions.csv",
        "pairwise_results.csv",
        "metrics.csv",
    ]:
        status = "Available" if (RESULTS_DIR / filename).exists() else "Pending"
        st.write(f"**{filename}:** {status}")


# --------------------------------------------------
# 2. CODE EVALUATION RESULTS
# --------------------------------------------------

elif section == "Code Evaluation Results":

    st.header("Code Evaluation Results")

    predictions = load_csv("predictions.csv")

    if predictions is None:
        show_missing_message("predictions.csv")

    else:
        st.subheader("Prediction Records")
        show_dataframe(predictions)

        st.subheader("Dimension Scores")
        show_dimension_charts(predictions)

        if "overall_verdict" in predictions.columns:
            st.subheader("Overall Verdict Distribution")
            st.bar_chart(
                predictions["overall_verdict"]
                .value_counts()
            )


# --------------------------------------------------
# 3. POINTWISE EVALUATION
# --------------------------------------------------

elif section == "Pointwise Evaluation":

    st.header("Pointwise Evaluation")

    predictions = load_csv("predictions.csv")

    if predictions is None:
        show_missing_message("predictions.csv")

    else:
        st.write(
            "Pointwise evaluation examines how each AI judge "
            "scores an individual code sample."
        )

        filters = predictions.copy()

        if "judge_name" in filters.columns:
            judges = sorted(filters["judge_name"].dropna().unique())
            selected_judge = st.selectbox("Select Judge", ["All"] + judges)

            if selected_judge != "All":
                filters = filters[
                    filters["judge_name"] == selected_judge
                ]

        if "prompt_strategy" in filters.columns:
            strategies = sorted(
                filters["prompt_strategy"].dropna().unique()
            )
            selected_strategy = st.selectbox(
                "Select Prompt Strategy",
                ["All"] + strategies,
            )

            if selected_strategy != "All":
                filters = filters[
                    filters["prompt_strategy"] == selected_strategy
                ]

        show_dataframe(filters)

        st.subheader("Dimension Score Distribution")
        show_dimension_charts(filters)


# --------------------------------------------------
# 4. PAIRWISE COMPARISON
# --------------------------------------------------

elif section == "Pairwise Comparison":

    st.header("Pairwise Comparison")

    pairwise = load_csv("pairwise_results.csv")

    if pairwise is None:
        show_missing_message("pairwise_results.csv")

    else:
        st.write(
            "Pairwise evaluation compares two code submissions "
            "and records which submission the judge prefers."
        )

        show_dataframe(pairwise)

        if "preferred_submission" in pairwise.columns:
            st.subheader("Submission Preference Distribution")
            st.bar_chart(
                pairwise["preferred_submission"].value_counts()
            )


# --------------------------------------------------
# 5. LLM JUDGE COMPARISON
# --------------------------------------------------

elif section == "LLM Judge Comparison":

    st.header("LLM Judge Comparison")

    predictions = load_csv("predictions.csv")

    if predictions is None:
        show_missing_message("predictions.csv")

    elif "judge_name" not in predictions.columns:
        st.warning("The judge_name column is missing.")

    else:
        score_columns = [
            "correctness_score",
            "security_score",
            "readability_score",
            "efficiency_score",
        ]

        available = [
            col for col in score_columns
            if col in predictions.columns
        ]

        if not available:
            st.info("No dimension score columns are available.")
        else:
            comparison = predictions.groupby("judge_name")[
                available
            ].mean()

            st.subheader("Average Scores by Judge")
            st.dataframe(comparison, use_container_width=True)
            st.bar_chart(comparison)


# --------------------------------------------------
# 6. PROMPT STRATEGY COMPARISON
# --------------------------------------------------

elif section == "Prompt Strategy Comparison":

    st.header("Prompt Strategy Comparison")

    predictions = load_csv("predictions.csv")

    if predictions is None:
        show_missing_message("predictions.csv")

    elif "prompt_strategy" not in predictions.columns:
        st.warning("The prompt_strategy column is missing.")

    else:
        score_columns = [
            "correctness_score",
            "security_score",
            "readability_score",
            "efficiency_score",
        ]

        available = [
            col for col in score_columns
            if col in predictions.columns
        ]

        if available:
            comparison = predictions.groupby(
                "prompt_strategy"
            )[available].mean()

            st.subheader("Average Scores by Prompt Strategy")
            st.dataframe(comparison, use_container_width=True)
            st.bar_chart(comparison)
        else:
            st.info("No dimension score columns are available.")


# --------------------------------------------------
# 7. HUMAN VS LLM AGREEMENT
# --------------------------------------------------

elif section == "Human vs LLM Agreement":

    st.header("Human vs LLM Agreement")

    agreement = load_agreement()

    if agreement is None:
        show_missing_message("metrics.csv")

    else:
        human_data = agreement[
            agreement["reference_type"] == "human"
        ] if "reference_type" in agreement.columns else pd.DataFrame()

        if human_data.empty:
            st.info(
                "Human agreement results are not available yet."
            )
        else:
            show_dataframe(human_data)

            if "dimension" in human_data.columns:
                dimensions = human_data["dimension"].dropna().unique()
                selected_dimension = st.selectbox(
                    "Select Dimension",
                    dimensions,
                )

                filtered = human_data[
                    human_data["dimension"] == selected_dimension
                ]
            else:
                filtered = human_data

            if "cohens_kappa" in filtered.columns:
                st.subheader("Cohen's Kappa")
                st.bar_chart(
                    filtered.set_index("judge_name")["cohens_kappa"]
                )

            if "rmse" in filtered.columns:
                st.subheader("RMSE")
                st.bar_chart(
                    filtered.set_index("judge_name")["rmse"]
                )


# --------------------------------------------------
# 8. BIAS ANALYSIS
# --------------------------------------------------

elif section == "Bias Analysis":

    st.header("Bias Analysis")

    bias_files = {
        "Adversarial Bias": "adversarial_bias.csv",
        "Self-Enhancement Bias": "self_enhancement_bias.csv",
        "Position Bias": "position_bias.csv",
        "Verbosity Bias": "verbosity_bias.csv",
    }

    for title, filename in bias_files.items():

        st.subheader(title)

        bias_data = load_csv(filename, BIAS_DIR)

        if bias_data is None:
            bias_data = load_csv(filename)

        if bias_data is None:
            show_missing_message(filename)
        else:
            show_dataframe(bias_data)


# --------------------------------------------------
# 9. METRICS AND VISUALIZATIONS
# --------------------------------------------------

elif section == "Metrics and Visualizations":

    st.header("Metrics and Visualizations")

    agreement = load_agreement()

    if agreement is not None:
        st.subheader("Agreement Metrics")
        show_dataframe(agreement)

    else:
        show_missing_message("metrics.csv")

    st.divider()

    st.subheader("Generated Graphs")
    show_saved_figures()


# --------------------------------------------------
# SIDEBAR FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "LLM-as-a-Judge Reliability Research Project"
)