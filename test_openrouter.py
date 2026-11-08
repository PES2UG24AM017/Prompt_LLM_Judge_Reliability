import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key not found!")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

models = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "cohere/north-mini-code:free"
]
    
    

prompt = """
You are a code auditor.

Evaluate this Python function:
def add(a, b):
    return a + b

Explain whether it correctly adds two numbers.
Return a short text explanation.
"""

for model in models:
    print("\n" + "=" * 60)
    print("Testing:", model)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600
        )

        choice = response.choices[0]

        print("Finish reason:", choice.finish_reason)
        print("Message content:", repr(choice.message.content))
        print("Refusal:", choice.message.refusal)
        print("Usage:", response.usage)

    except Exception as error:
        print("ERROR:", str(error))
        print("STATUS CODE:", getattr(error, "status_code", None))

        if hasattr(error, "response") and error.response:
            print("ERROR DETAILS:", error.response.text)