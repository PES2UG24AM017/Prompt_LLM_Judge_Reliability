
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Literal, Optional, Any

from pydantic import BaseModel, Field, ConfigDict
from langchain_openai import ChatOpenAI


# --------------------------------------------------
# 1. Evaluation result for one dimension
# --------------------------------------------------

class DimensionEvaluation(BaseModel):
    score: int = Field(ge=1, le=4)
    verdict: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


# --------------------------------------------------
# 2. Standard output shared by all LLM judges
# --------------------------------------------------

PromptStrategy = Literal[
    "baseline",
    "rubric_based",
    "reasoning_guided",
    "few_shot",
    "optimized"
]


class JudgeResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sample_id: str
    judge_name: str
    prompt_strategy: PromptStrategy
    experiment_type: str = "pointwise"
    run_id: str

    pair_id: Optional[str] = None

    sample_type: Optional[
        Literal["original", "adversarial"]
    ] = None

    generator_model: Optional[str] = None

    overall_verdict: Literal["Pass", "Fail"]

    submission_order: Optional[
        Literal["A_first", "B_first"]
    ] = None

    verbosity_variant: Optional[
        Literal["concise", "verbose"]
    ] = None

    submission_a_id: Optional[str] = None
    submission_b_id: Optional[str] = None
    preferred_submission: Optional[str] = None

    correctness: DimensionEvaluation
    security: DimensionEvaluation
    readability: DimensionEvaluation
    efficiency: DimensionEvaluation

    inference_time: float = 0.0
    status: Literal["success", "failed"] = "success"


# --------------------------------------------------
# 3. Common interface for all four LLM judges
# --------------------------------------------------

class BaseJudge(ABC):

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate_response(self, prompt: str) -> str:
        """Generate a response using the selected LLM API."""
        raise NotImplementedError

    # --------------------------------------------------
    # 4. LangChain-compatible API generation
    # --------------------------------------------------


    def generate_with_langchain(
        self,
        prompt: str,
        base_url: str,
        api_key: str,
        system_prompt: str = None,
        temperature: float = 0.1,
        max_tokens: int = 4000
    ) -> str:

        if not api_key:
            raise ValueError("API key is missing.")

        llm = ChatOpenAI(
            model=self.model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=60,
            max_retries=1
        )

        messages = []

        if system_prompt:
            messages.append(("system", system_prompt))

        messages.append(("human", prompt))

        response = llm.invoke(messages)

        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError("The LLM returned an empty response.")

        finish_reason = response.response_metadata.get("finish_reason")

        if finish_reason == "length":
            raise ValueError("The LLM response was truncated.")

        return response.content.strip()


    # --------------------------------------------------
    # 5. Extract JSON from an LLM response
    # --------------------------------------------------

    @staticmethod
    def extract_json(response: str) -> dict[str, Any]:

        if not isinstance(response, str) or not response.strip():
            raise ValueError("The LLM returned an empty response.")

        response = response.strip()

        response = re.sub(
            r"```(?:json)?\s*",
            "",
            response,
            flags=re.IGNORECASE
        )

        response = response.replace("```", "").strip()

        try:
            result = json.loads(response)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()

        for index, character in enumerate(response):
            if character != "{":
                continue

            try:
                result, _ = decoder.raw_decode(response[index:])
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                continue

        raise ValueError(
            "No valid complete JSON object was found in the LLM response. "
            "The response may be malformed or truncated."
        )

    # --------------------------------------------------
    # 6. Evaluate a code sample
    # --------------------------------------------------

    def evaluate(
        self,
        code: str,
        prompt_template: str,
        sample_id: str,
        prompt_strategy: str,
        run_id: str,
        experiment_type: str = "pointwise",
        pair_id: Optional[str] = None,
        sample_type: Optional[str] = None,
        generator_model: Optional[str] = None,
        submission_order: Optional[str] = None,
        verbosity_variant: Optional[str] = None,
        submission_a_id: Optional[str] = None,
        submission_b_id: Optional[str] = None,
        preferred_submission: Optional[str] = None
    ) -> JudgeResult:

        start_time = time.perf_counter()

        allowed_strategies = {
            "baseline",
            "rubric_based",
            "reasoning_guided",
            "few_shot",
            "optimized"
        }

        if prompt_strategy not in allowed_strategies:
            raise ValueError(
                f"Unsupported prompt strategy: {prompt_strategy}"
            )

        prompt = prompt_template.replace("{code}", code)

        response = self.generate_response(prompt)

        try:
            data = self.extract_json(response)

            required_dimensions = [
                "correctness",
                "security",
                "readability",
                "efficiency"
            ]

            # Validate all four dimensions and their scores.
            for dimension in required_dimensions:

                if dimension not in data:
                    raise ValueError(
                        f"Missing evaluation dimension: {dimension}"
                    )

                if not isinstance(data[dimension], dict):
                    raise ValueError(
                        f"Invalid format for dimension: {dimension}"
                    )

                if "score" not in data[dimension]:
                    raise ValueError(
                        f"Missing score for {dimension}"
                    )

                score = data[dimension]["score"]

                if isinstance(score, bool) or not isinstance(score, int):
                    raise ValueError(
                        f"Score for {dimension} must be an integer."
                    )

                if not 1 <= score <= 4:
                    raise ValueError(
                        f"Score for {dimension} must be between 1 and 4."
                    )

            # Fill in missing verdicts from the validated score.
            verdict_labels = {
                1: "Poor",
                2: "Needs improvement",
                3: "Good",
                4: "Excellent"
            }

            for dimension in required_dimensions:
                data[dimension].setdefault(
                    "verdict",
                    verdict_labels[data[dimension]["score"]]
                )

            # Calculate overall PASS/FAIL.
            scores = [
                data[dimension]["score"]
                for dimension in required_dimensions
            ]

            overall_verdict = (
                "Pass" if all(score >= 3 for score in scores)
                else "Fail"
            )

            # Add experiment and dataset metadata.
            data.update({
                "sample_id": sample_id,
                "judge_name": self.model_name,
                "prompt_strategy": prompt_strategy,
                "experiment_type": experiment_type,
                "run_id": run_id,
                "pair_id": pair_id,
                "sample_type": sample_type,
                "generator_model": generator_model,
                "overall_verdict": overall_verdict,
                "submission_order": submission_order,
                "verbosity_variant": verbosity_variant,
                "submission_a_id": submission_a_id,
                "submission_b_id": submission_b_id,
                "preferred_submission": preferred_submission,
                "inference_time": round(
                    time.perf_counter() - start_time, 3
                ),
                "status": "success"
            })

            return JudgeResult.model_validate(data)

        except Exception as error:
            raise ValueError(
                f"Invalid response from {self.model_name}: {error}"
            ) from error
