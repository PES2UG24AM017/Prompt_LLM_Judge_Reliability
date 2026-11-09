
import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge

load_dotenv()

logger = logging.getLogger(__name__)


class DotsJudge(BaseJudge):
    def __init__(self):
        self.model_name = "dots-studio/dots-3-note-preview:free"

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in .env file.")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        super().__init__(model_name=self.model_name)

    def generate_response(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert code auditor. "
                        "Return only valid JSON matching the requested "
                        "structure. Do not include Markdown or commentary."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=6000,
        )

        if not response.choices:
            raise ValueError("Dots returned no response choices.")

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise ValueError("Dots response was truncated.")

        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Dots returned empty response content.")

        logger.info(
            "Judge response received: model=%s finish_reason=%s",
            self.model_name,
            choice.finish_reason,
        )

        return content.strip()
