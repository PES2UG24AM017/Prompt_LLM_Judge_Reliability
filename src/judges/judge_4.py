import os
import logging
from dotenv import load_dotenv
from src.judges.base_judge import BaseJudge

load_dotenv()
logger = logging.getLogger(__name__)


class DotsJudge(BaseJudge):
    def __init__(self):
        super().__init__(model_name="dots-studio/dots-3-note-preview:free")

        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OpenRouter API key not found!")

        self.base_url = "https://openrouter.ai/api/v1"

    def generate_response(self, prompt: str) -> str:
        system_prompt = (
            "You are an expert code auditor. "
            "Evaluate the submitted code carefully. "
            "Return only valid JSON matching the requested structure. "
            "Do not include Markdown or extra commentary."
        )

        content = self.generate_with_langchain(
            prompt=prompt,
            base_url=self.base_url,
            api_key=self.api_key,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=6000
        )

        logger.info("Judge response received: model=%s", self.model_name)
        return content