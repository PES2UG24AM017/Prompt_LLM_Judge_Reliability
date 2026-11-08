
import os
from dotenv import load_dotenv
from openai import OpenAI

from src.judges.base_judge import BaseJudge

load_dotenv()


class CohereJudge(BaseJudge):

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

        if not response.choices:
            raise ValueError("Groq returned no response choices.")

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("Groq returned empty response.")

        return content.strip()
