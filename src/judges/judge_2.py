
import os
import logging

from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge


load_dotenv()

logger = logging.getLogger(__name__)


class GroqGPTOSSJudge(BaseJudge):

    def __init__(self):
        super().__init__("openai/gpt-oss-120b")

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("Groq API key not found!")

        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key
        )

    def generate_response(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=4000,
            temperature=0.1
        )

        # Check whether the API returned any choices
        if not response.choices:
            raise ValueError(
                "Groq returned no response choices."
            )

        choice = response.choices[0]

        # Check whether the response was truncated
        if choice.finish_reason == "length":
            raise ValueError(
                "Groq response was truncated."
            )

        content = choice.message.content

        # Check for missing or empty response content
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Groq returned empty response content."
            )

        # Log response metadata without printing the full response
        logger.info(
            "Judge response received: model=%s finish_reason=%s",
            self.model_name,
            choice.finish_reason
        )

        return content.strip()
