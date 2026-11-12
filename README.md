# Prompt LLM Judge Reliability Evaluation Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E)

## 📌 Project Overview

The **Prompt LLM Judge Reliability Evaluation Platform** is a comprehensive evaluation framework designed to audit the reliability, consistency, and biases of LLM-as-a-Judge models in the context of automated code review.

This project measures how closely Large Language Models align with human annotators and ground-truth benchmarks across four critical dimensions: **Correctness, Security, Readability, and Efficiency**, using an ordinal 1–4 scoring scale.

## ✨ Key Features

* **Multi-Judge Integration:** Evaluates code using multiple models via OpenRouter and Groq APIs (e.g., Nemotron 3 Ultra, Nemotron 3.5 Lightning, GPT-OSS-120B, and Dots 3 Note Preview).
* **Rigorous Statistical Metrics:** Utilizes **Quadratic Weighted Cohen's Kappa** to measure chance-adjusted agreement (heavily penalizing large scoring discrepancies on our 1–4 scale) alongside **RMSE** for numerical deviation.
* **Bias Analysis Pipeline:** Framework designed to test for:
  * *Adversarial Verdict Flip Rate (VFR)*
  * *Position Bias (A/B vs. B/A ordering)*
  * *Self-Enhancement Bias (Generator-model attribution)*
  * *Verbosity Bias (Concise vs. Verbose preferences)*
* **Interactive Dashboard:** A Streamlit-based visualization hub for Pointwise evaluations, Pairwise comparisons, Metrics, and Bias charting.

## 📂 Repository Structure

```text
Prompt_LLM_Judge_Reliability/
├── dashboard/
│   └── app.py                                  # Streamlit dashboard application
├── dataset/
│   ├── processed/                              # Processed dataset outputs
│   ├── raw/                                    # 20 original & 20 adversarial Python snippets (S001.py - S020_adv.py)
│   ├── bias_metadata.csv                       # Metadata for verbosity and self-enhancement tracking
│   ├── dataset_info.md                         # Dataset documentation and statistics
│   ├── ground_truth.csv                        # Reference scores for benchmark dataset
│   └── human_annotations.csv                   # Human evaluator baseline scores
├── prompts/
│   ├── baseline.txt                            # Baseline evaluation prompt
│   ├── optimized.txt                           # Optimized evaluation prompt
│   └── rubric_based.txt                        # Rubric-based evaluation prompt
├── results/
│   ├── figures/                                # Exported evaluation charts
│   │   ├── cohens_kappa.png
│   │   ├── dimension_scores.png
│   │   ├── human_llm_agreement.png
│   │   ├── model_comparison.png
│   │   ├── position_bias.png
│   │   ├── prompt_strategy_comparison.png
│   │   └── rmse_comparison.png
│   ├── handoff/                                # Pre-generated JSON artifacts (Token-saving cache)
│   │   ├── bias_results.json
│   │   ├── pairwise_results.json
│   │   ├── pointwise_results.json
│   │   └── prompt_comparison_results.json
│   ├── processed/                              # Formatted CSV predictions
│   │   ├── pointwise_predictions.csv
│   │   └── prompt_comparison_predictions.csv
│   ├── raw/                                    # Active raw JSON outputs from LLM judges
│   │   ├── bias_results.json
│   │   ├── pairwise_results.json
│   │   ├── pointwise_results.json
│   │   └── prompt_comparison_results.json
│   └── metrics.csv                             # Final calculated Cohen's Kappa & RMSE metrics
├── src/
│   ├── dataset/
│   │   ├── prepare_dataset.py                  # Dataset formatting utilities
│   │   └── validate_dataset.py                 # Dataset schema and integrity checks
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── agreement.py                        # Human-LLM and Ground-Truth agreement logic
│   │   ├── bias_analysis.py                    # Bias evaluation algorithms
│   │   ├── data_adapter.py                     # Unified data loader for results and handoff files
│   │   ├── metrics.py                          # Quadratic Weighted Cohen's Kappa & RMSE implementations
│   │   └── position_adapter.py                 # Position bias data formatting
│   ├── experiments/
│   │   ├── prepare_handoff.py                  # Bundles evaluation outputs into results/handoff/
│   │   ├── run_bias_tests.py                   # Executes bias evaluation experiments
│   │   ├── run_pairwise.py                     # Executes pairwise LLM comparisons
│   │   ├── run_pointwise.py                    # Executes pointwise LLM scoring
│   │   └── run_prompt_comparison.py            # Evaluates baseline vs. rubric vs. optimized prompts
│   ├── judges/
│   │   ├── base_judge.py                       # Abstract base class for LLM judges
│   │   ├── judge_1.py                          # Judge 1 wrapper implementation
│   │   ├── judge_2.py                          # Judge 2 wrapper implementation
│   │   ├── judge_3.py                          # Judge 3 wrapper implementation
│   │   ├── judge_4.py                          # Judge 4 wrapper implementation
│   │   ├── judge_manager.py                    # Orchestrates multi-judge execution
│   │   ├── test_all_judges.py                  # Integration test for all judges
│   │   ├── test_judge_1.py                     # Unit test for Judge 1
│   │   ├── test_judge_2.py                     # Unit test for Judge 2
│   │   ├── test_judge_3.py                     # Unit test for Judge 3
│   │   ├── test_judge_4.py                     # Unit test for Judge 4
│   │   └── test_judge_manager.py               # Unit test for JudgeManager
│   └── visualization/
│       ├── __init__.py
│       └── plots.py                            # Matplotlib chart generation logic
├── tests/
│   ├── test_actual_agreement.py                # Tests agreement calculation on real results
│   ├── test_bias.py                          # Tests bias analysis pipeline
│   ├── test_evaluation.py                    # Tests core evaluation metrics
│   └── test_plots.py                         # Tests chart generation
├── .env                                        # Local API keys (ignored by Git)
├── .env.example                                # Template for API keys
├── .gitignore                                  # Git ignore rules
├── methodology.md                              # Detailed documentation of scoring methodology
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
├── run_bias_analysis.py                        # Entrypoint: Generates bias results from predictions
├── run_evaluation.py                           # Entrypoint: Processes raw data and calculates metrics
├── run_visualizations.py                       # Entrypoint: Exports matplotlib charts to results/figures/
└── test_openrouter.py                          # Utility script to verify OpenRouter API connectivity
```

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/PES2UG24AM017/Prompt_LLM_Judge_Reliability.git
   cd Prompt_LLM_Judge_Reliability
   ```

2. **Set up a virtual environment:**
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   
   # Linux/Mac
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Copy `.env.example` to `.env` in the root directory and add your API keys:
   ```ini
   OPENROUTER_API_KEY=your_openrouter_key_here
   GROQ_API_KEY=your_groq_key_here
   ```

## 🚀 Running the Pipeline

The project uses pre-generated artifacts in `results/handoff/` so you can run the full evaluation and dashboard pipeline without spending API tokens.

1. **Generate Evaluation Metrics:**
   ```bash
   python run_evaluation.py
   ```
2. **Run Bias Analysis:**
   ```bash
   python run_bias_analysis.py
   ```
3. **Generate Visualizations:**
   ```bash
   python run_visualizations.py
   ```
4. **Launch the Dashboard:**
   ```bash
   python -m streamlit run dashboard/app.py
   ```
   Navigate to `http://localhost:8501` to view the interactive dashboard.

## 📊 Evaluation Data Schema

* **`sample_id`**: Unique identifier for the code snippet (`S001`–`S020` and adversarial counterparts `S001_adv`–`S020_adv`).
* **`dimension`**: Code auditing axis (`correctness`, `security`, `readability`, `efficiency`).
* **`reference_type`**: Distinguishes between `human` annotations (`human_annotations.csv`) and expert `ground_truth` (`ground_truth.csv`).
* **`cohens_kappa`**: Quadratic weighted inter-rater reliability score. *Note: Scikit-learn outputs `NaN` for constant/degenerate score distributions where expected variance is zero.*

## ⚠️ Current Limitations & Future Work

* **Sample Overlap:** Current human-LLM agreement overlaps are limited to 8 unique samples. Cohen's Kappa values should be interpreted as a framework baseline rather than definitive LLM behavior.
* **Missing Bias Metadata:** Self-Enhancement and Verbosity bias tests are currently inactive pending full population of `dataset/bias_metadata.csv` (generator model attribution and concise/verbose pair ID mapping).
* **Adversarial Testing:** Requires full matched-pair JSON evaluations for `S001`–`S020` and `S001_adv`–`S020_adv` to calculate valid Verdict Flip Rates (VFR).

## 👥 Team

* **A U Divyaa Rukshana** - PES2UG24AM002
* **Amrithaa D J** - PES2UG24AM017
* **Ananya Dharani A.P** - PES2UG24AM018
* **Anwesha Manik** - PES2UG24AM023
