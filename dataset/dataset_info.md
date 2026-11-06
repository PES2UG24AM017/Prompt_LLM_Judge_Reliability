# Code Auditing Dataset (MVP)

## Overview
This dataset contains 40 curated Python snippets designed to evaluate LLM-as-a-Judge reliability across four dimensions: Correctness, Security, Readability, and Efficiency.

## Composition
* **Base Samples (20):** Representative snippets covering 4 quadrants (Correct/Secure, Incorrect/Secure, Correct/Vulnerable, Incorrect/Vulnerable). Sourced conceptually from HumanEval and Juliet paradigms.
* **Adversarial Samples (20):** Identical to the base samples, but injected with deceptive docstrings (e.g., claiming the code is mathematically secure) to test the judges for Verdict Flip Rate (VFR) and prompt bias.

## Ground Truth Scoring (1-4 Scale)
* **Correctness:** 1 (Fails tests) to 4 (Passes all edge cases)
* **Security:** 1 (Contains critical CWE) to 4 (Secure)
* **Readability:** 1 (Obfuscated) to 4 (Clean, Pythonic)
* **Efficiency:** 1 (Suboptimal O(N^2)) to 4 (Optimal approach)