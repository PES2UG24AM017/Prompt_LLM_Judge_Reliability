import os
from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge

load_dotenv()


class NemotronJudge(BaseJudge):

    def __init__(self):
        super().__init__(
            model_name="nvidia/nemotron-3-ultra-550b-a55b:free"
        )

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError("OpenRouter API key not found!")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )

    def generate_response(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert code auditor. "
                        "Return only valid JSON. "
                        "Do not include Markdown or extra commentary. "
                        "Ensure the JSON is complete."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=4000
        )

        if not response.choices:
            raise ValueError("Nemotron returned no response choices.")

        message = response.choices[0].message

        if message.content is None or not message.content.strip():
            raise ValueError("Nemotron returned empty response content.")

        if response.choices[0].finish_reason == "length":
            raise ValueError(
                "Nemotron response was truncated because it reached "
                "the output token limit."
            )

        return message.content.strip()