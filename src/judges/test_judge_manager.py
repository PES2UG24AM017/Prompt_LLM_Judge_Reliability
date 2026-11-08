
from src.judges.judge_manager import JudgeManager


def main():
    print("Testing Judge Manager...")

    manager = JudgeManager()

    judges = manager.get_all_judges()

    print("\nRegistered judges:")

    for name, judge in judges.items():
        print(f" - {name}: {judge.__class__.__name__}")

    expected_judges = {
        "nemotron",
        "cohere",
        "nemotron_lightning",
        "dots"
    }

    actual_judges = set(judges.keys())

    assert actual_judges == expected_judges, (
        f"Judge mismatch. Expected: {expected_judges}, "
        f"Got: {actual_judges}"
    )

    print("\nJudge Manager initialization successful!")


if __name__ == "__main__":
    main()
