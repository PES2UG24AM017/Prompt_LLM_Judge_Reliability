
import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge

load_dotenv()

logger = logging.getLogger(__name__)


class NemotronLightningJudge(BaseJudge):

    def __init__(self):
        self.model_name = "nvidia/nemotron-3.5-lightning:free"

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found in .env file."
            )

        super().__init__(model_name=self.model_name)

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=60.0,
            max_retries=1
        )

    def generate_response(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return one valid JSON object only. "
                        "Include correctness, security, readability "
                        "and efficiency. Every dimension MUST contain "
                        "score (integer 1-4), verdict (string), "
                        "confidence (number 0-1), and evidence (string). "
                        "Never omit any required field. Do not use "
                        "Markdown code fences."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=4000,
            temperature=0.1,
            extra_body={"reasoning": {"effort": "none"}}
        )

        if not response.choices:
            raise ValueError(
                "Nemotron Lightning returned no response choices."
            )

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise ValueError(
                "Nemotron Lightning response was truncated."
            )

        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Nemotron Lightning returned empty response content."
            )

        logger.info(
            "Judge response received: model=%s finish_reason=%s",
            self.model_name,
            choice.finish_reason
        )

        return content.strip()
