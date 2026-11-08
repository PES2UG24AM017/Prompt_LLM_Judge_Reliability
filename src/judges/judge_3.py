
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge


load_dotenv()


class NemotronLightningJudge(BaseJudge):

    def __init__(self):
        self.model_name = "nvidia/nemotron-3.5-lightning:free"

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
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=2000,
            extra_body={
                "reasoning": {
                    "effort": "none"
                }
            }
        )

        message = response.choices[0].message

        print("DEBUG MESSAGE:", message.model_dump())

        if message.content is None:
            raise ValueError(
                "Nemotron Lightning returned no text content. "
                "Check the provider response and reasoning configuration."
            )

        return message.content
