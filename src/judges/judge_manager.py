
from src.judges.judge_1 import NemotronJudge
from src.judges.judge_2 import GroqGPTOSSJudge
from src.judges.judge_3 import NemotronLightningJudge
from src.judges.judge_4 import DotsJudge


class JudgeManager:
    """
    Manages all four LLM judges and provides
    a common interface for evaluation.
    """

    def __init__(self):

        self.judges = {
            "nemotron": NemotronJudge(),
            "groq_gpt_oss": GroqGPTOSSJudge(),
            "nemotron_lightning": NemotronLightningJudge(),
            "dots": DotsJudge()
        }

    def get_judge(self, judge_name):

        if judge_name not in self.judges:
            raise ValueError(
                f"Unknown judge: {judge_name}"
            )

        return self.judges[judge_name]

    def get_all_judges(self):

        return self.judges

    def evaluate_all(
        self,
        code,
        prompt_template,
        sample_id,
        prompt_strategy,
        run_id
    ):

        results = {}

        for name, judge in self.judges.items():

            try:
                print(f"Running {name}...")

                result = judge.evaluate(
                    code=code,
                    prompt_template=prompt_template,
                    sample_id=sample_id,
                    prompt_strategy=prompt_strategy,
                    run_id=run_id
                )

                results[name] = result.model_dump()

            except Exception as error:

                results[name] = {
                    "status": "failed",
                    "error": str(error)
                }

        return results

