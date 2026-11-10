
import os
from dotenv import load_dotenv
from src.judges.base_judge import BaseJudge

load_dotenv()


class NemotronJudge(BaseJudge):

    def __init__(self):
        super().__init__(
            model_name="nvidia/nemotron-3-ultra-550b-a55b:free"
        )

        self.api_key = os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError("OpenRouter API key not found!")

        self.base_url = "https://openrouter.ai/api/v1"

    def generate_response(self, prompt: str) -> str:

        system_prompt = (
            "You are an expert code auditor. "
            "Return only valid JSON. "
            "Do not include Markdown or extra commentary. "
            "Ensure the JSON is complete."
        )

        return self.generate_with_langchain(
            prompt=prompt,
            base_url=self.base_url,
            api_key=self.api_key,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=4000
        )
