import json
import re
import time
from abc import ABC, abstractmethod
from typing import Literal, Optional

from pydantic import BaseModel, Field


# 1. Evaluation result for one code-quality dimension
class DimensionEvaluation(BaseModel):
    score: int = Field(ge=1, le=4)
    verdict: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


# 2. Standard output shared by all LLM judges
class JudgeResult(BaseModel):
    sample_id: str
    judge_name: str

    prompt_strategy: Literal[
        "baseline",
        "rubric_based",
        "optimized"
    ]

    experiment_type: str = "pointwise"
    run_id: str

    # Additional dataset and bias-analysis metadata
    pair_id: Optional[str] = None
    sample_type: Optional[Literal["original", "adversarial"]] = None
    generator_model: Optional[str] = None
    overall_verdict: Literal["Pass", "Fail"]

    submission_order: Optional[
        Literal["A_first", "B_first"]
    ] = None

    verbosity_variant: Optional[
        Literal["concise", "verbose"]
    ] = None

    # Pairwise experiment fields
    submission_a_id: Optional[str] = None
    submission_b_id: Optional[str] = None
    preferred_submission: Optional[str] = None

    # Four evaluation dimensions
    correctness: DimensionEvaluation
    security: DimensionEvaluation
    readability: DimensionEvaluation
    efficiency: DimensionEvaluation

    inference_time: float = 0.0
    status: Literal["success", "failed"] = "success"


# 3. Common interface for all four models
class BaseJudge(ABC):

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate_response(self, prompt: str) -> str:
        """Generate a response using the selected LLM API."""
        pass

    # 4. Evaluate a code sample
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

        prompt = prompt_template.replace("{code}", code)

        response = self.generate_response(prompt)

        # Remove optional Markdown JSON fences
        response = response.strip()
        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE
        ).strip()

        try:
            data = json.loads(response)

            # Calculate the overall verdict consistently
            scores = [
                data["correctness"]["score"],
                data["security"]["score"],
                data["readability"]["score"],
                data["efficiency"]["score"]
            ]

            overall_verdict = (
                "Pass" if all(score >= 3 for score in scores)
                else "Fail"
            )

            # Add experiment and dataset metadata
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
