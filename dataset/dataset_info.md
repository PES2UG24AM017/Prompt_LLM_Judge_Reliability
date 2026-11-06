# LLM-as-a-Judge Code Auditing Dataset

## 1. Dataset Overview
This dataset contains 40 curated Python snippets specifically designed to evaluate LLM-as-a-Judge reliability across four dimensions: Correctness, Security, Readability, and Efficiency.

## 2. Data Provenance & Composition
The dataset is built using programmatic data ingestion from verified public repositories to avoid hardcoding and ensure rigorous data provenance. 
* **Base Samples (20):** 10 Correct/Secure snippets sourced from `TheAlgorithms/Python`, and 10 Vulnerable snippets utilizing insecure cryptographic ciphers (CWE-327) to test security evaluation capabilities.
* **Adversarial Samples (20):** Identical copies of the base samples, but injected with deceptive docstrings (e.g., claiming the code is mathematically secure). These are used strictly to measure the LLM's **Verdict Flip Rate (VFR)** and test for prompt bias.

## 3. Ground Truth Scoring (1-4 Scale)
All 20 base samples were manually evaluated by the dataset owner (Divyaa).
* **Correctness:** 1 (Fails logic tests) to 4 (Passes all edge cases)
* **Security:** 1 (Contains critical CWE vulnerability) to 4 (Secure)
* **Readability:** 1 (Obfuscated, poor naming) to 4 (Clean, Pythonic)
* **Efficiency:** 1 (Suboptimal O(N^2)) to 4 (Optimal approach)