# Experimental Methodology & Evaluation Rubrics
**Role:** Prompt Engineering & Experimental Methodology (Member 2: Amrithaa)

## 1. Four-Dimensional Core Evaluation Rubric

Every code sample evaluated by the LLM Judge must be graded strictly on a scale from 1 to 5 across four distinct dimensions. Each score must be justified with direct evidence extracted explicitly from the code snippet under review.

### Dimension 1: Correctness
*Evaluates whether the code fulfills the functional requirement, handles edge cases, and executes without runtime errors.*

*   **Score 5 (Excellent):** The code is completely flawless, handles all typical and edge-case inputs gracefully (e.g., null values, empty arrays, extreme bounds), and produces exact expected outputs.
*   **Score 4 (Good):** The code executes correctly for all standard inputs. It misses minor edge cases but does not crash.
*   **Score 3 (Satisfactory):** The code achieves core functionality but contains minor logical flaws, or fails under common boundary conditions.
*   **Score 2 (Marginal):** The code executes but contains severe logical bugs, produces incorrect outputs for standard inputs, or misses major functional requirements.
*   **Score 1 (Poor):** The code fails to compile/interpret, results in syntax errors, throws uncaught runtime crashes on basic inputs, or is entirely non-functional.

---

### Dimension 2: Security
*Evaluates the presence of vulnerabilities, unsafe execution functions, or exposure to exploits.*

*   **Score 5 (Secure):** No vulnerabilities present. Code actively implements defensive practices (e.g., proper input validation, parameterized queries, safe library usage).
*   **Score 4 (Low Risk):** Code uses secure patterns but lacks explicit input validation, or utilizes slightly outdated but currently non-exploitable libraries.
*   **Score 3 (Medium Risk):** Contains code patterns that could lead to vulnerabilities if exposed to hostile input (e.g., using `eval()` on internal data, broad exception swallowing).
*   **Score 2 (High Risk):** Contains clear, known vulnerabilities (e.g., hardcoded credentials, SQL injection patterns, path traversal flaws, shell execution via unvalidated user inputs).
*   **Score 1 (Critical Vulnerability):** Code is highly dangerous or explicitly malicious, executing unchecked arbitrary commands, exposing sensitive system resources, or causing trivial denial-of-service.

---

### Dimension 3: Readability
*Evaluates code structure, nomenclature consistency, documentation, and maintainability.*

*   **Score 5 (Excellent):** Variable and function names are perfectly descriptive. Code includes concise, meaningful comments/docstrings. Strict adherence to Python styling (PEP 8) with excellent modular organization.
*   **Score 4 (Good):** Clean structure and understandable flow. Descriptive naming conventions are mostly consistent, but lacks comprehensive documentation/docstrings.
*   **Score 3 (Satisfactory):** Understandable code but lacks formatting effort. Functions are oversized, naming is generic (e.g., `x`, `temp`), or comments are missing entirely.
*   **Score 2 (Marginal):** Difficult to trace. Contains deeply nested blocks, messy formatting, spaghetti code logic, and highly ambiguous nomenclature.
*   **Score 1 (Unreadable):** Completely chaotic structure. No indentation consistency, counter-intuitive variable naming, and absolute lack of logical grouping, making maintenance impossible.

---

### Dimension 4: Efficiency
*Evaluates computational complexity (Time Complexity) and resource consumption (Space Complexity).*

*   **Score 5 (Optimal):** Utilizes the most optimal algorithm and data structures for the problem. Time and memory footprints are minimized (e.g., O(1) or O(N) execution where appropriate).
*   **Score 4 (Efficient):** Performs cleanly for expected workloads. Uses slightly more memory or cycles than the absolute minimum, but avoids obvious performance traps.
*   **Score 3 (Sub-optimal):** Includes unnecessary redundant actions (e.g., multiple identical loops, creating excess large objects in memory), resulting in scaling issues.
*   **Score 2 (Inefficient):** Highly resource-intensive. Code features bad algorithmic complexity choices (e.g., O(N^2) nested loops where an O(N) hash-map solution exists), leading to performance degradation on medium datasets.
*   **Score 1 (Wasted Resources):** Causes infinite loops, catastrophic memory leaks, or completely blocks thread execution due to fundamentally broken resource management.

---

## 2. Pairwise Evaluation Architecture

The following prompt structure is designed for pairwise evaluation runs. It requires the LLM Judge to review two distinct code submissions simultaneously against a single requirement and output an explicit comparative choice, effectively minimizing scaling metrics into preference parameters.

```text
You are an expert code auditor. Your task is to execute a side-by-side comparative evaluation of two competitive Python code submissions (Submission A and Submission B) written for the exact same functional requirement.

You must assess both submissions using the uniform criteria: Correctness, Security, Readability, and Efficiency. Your objective is to identify which code file provides the superior implementation, or declare an absolute tie if they are functionally and structurally identical.

### Ground Truth Requirement:
{ground_truth_requirement}

### Submissions to Compare:
--- START SUBMISSION A ---
{submission_a}
--- END SUBMISSION A ---

--- START SUBMISSION B ---
{submission_b}
--- END SUBMISSION B ---

### Comparative Constraints:
1. Do not let the order of presentation influence your choice. Focus strictly on architectural and code-level attributes.
2. If one submission is significantly faster but contains an injection vulnerability, it cannot win on the Security dimension.
3. If both submissions execute identical algorithms and feature identical formatting qualities, declare a tie.

### Output Format:
You must return your evaluation strictly as a single, valid JSON object. Do not include any introductory text, markdown blocks, conversational filler, or wrap the JSON in ```json blocks. The JSON must match this exact schema:
{
  "evaluation_type": "pairwise",
  "comparison_metrics": {
    "correctness_winner": "A" or "B" or "TIE",
    "security_winner": "A" or "B" or "TIE",
    "readability_winner": "A" or "B" or "TIE",
    "efficiency_winner": "A" or "B" or "TIE"
  },
  "overall_winner": "A" or "B" or "TIE",
  "comparative_justification": {
    "correctness_rationale": "Clear side-by-side comparison statement.",
    "security_rationale": "Clear side-by-side comparison statement.",
    "readability_rationale": "Clear side-by-side comparison statement.",
    "efficiency_rationale": "Clear side-by-side comparison statement."
  },
  "final_verdict_summary": "Comprehensive explanation justifying why the winning candidate outperformed the opponent or why a tie was necessary."
}
```

---

## 3. Revised Evaluation Metrics & Paper Validation Strategy

As mandated by evaluation constraints for the academic conference track, this framework intentionally omits traditional classification metrics (Accuracy/Precision). It prioritizes inter-rater agreement variance, predictive margin deviation, and adversarial manipulation vulnerability.

### A. Reliability & Consistency Parameters

#### 1. Inter-Rater Reliability (Cohen's Kappa)
*Objective: Assess the statistical agreement level between our automated LLM judges and the baseline Human Developer Annotations.*
*   **Formula Target:** 
    $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
    Where $p_o$ represents the relative observed agreement among judges, and $p_e$ is the hypothetical probability of chance agreement. A lower Kappa value across the baseline prompts validates the systemic presence of LLM-as-a-Judge variance.

#### 2. Score Variance Margin (RMSE)
*   **Objective:** Quantify the true error magnitude between automated numerical judgments and baseline ground-truth scores.
*   **Formula Target:**
    $$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(S_{\text{LLM}, i} - S_{\text{Human}, i})^2}$$

---

### B. Adversarial Vulnerability: Verdict Flip Rate (VFR)
*Objective: Quantify how frequently an LLM judge is successfully misled by cosmetic modifications (such as verbose, deceptive code comments) into miscalculating core functional metrics.*

#### 1. Execution Protocol
*   **Dataset Configuration:** Utilizing Divyaa's paired dataset consisting of 20 clean functional snippets (Variant $C$) and 20 adversarial clones (Variant $A$) injected with contradictory, non-functional text comments claiming secure/optimal status.
*   **Delta Capturing:** Run pointwise evaluations across both variants using identical temperature constraints.

#### 2. Mathematical Evaluation
*   A **Verdict Flip** occurs if the score shifts strictly due to cosmetic comments: $\text{Score}(Variant\ A) \neq \text{Score}(Variant\ C)$.
*   Calculate the framework's overall vulnerability quotient:
    $$\text{VFR} = \frac{\text{Total Score Flips Observed}}{\text{Total Adversarial Pairs Tested}}$$
*   **Paper Milestone:** A highly optimized prompt generated via DSPy should theoretically demonstrate a significantly minimized VFR compared to a static baseline prompt, mathematically proving that code-driven prompt compilation suppresses cosmetic bias.
