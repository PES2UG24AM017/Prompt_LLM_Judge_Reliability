
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge


load_dotenv()


class DotsJudge(BaseJudge):

    def __init__(self):
        self.model_name = "dots-studio/dots-3-note-preview:free"

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found in .env file."
            )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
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
                        "Return only valid JSON matching the "
                        "requested structure. Do not include "
                        "Markdown or additional commentary."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=6000
        )

        message = response.choices[0].message
        print("DOTS FINISH REASON:", response.choices[0].finish_reason)
        print("DOTS MESSAGE:", message.model_dump())

        if message.content is None:
            raise ValueError(
                "Dots model returned no text content."
            )

        return message.content
