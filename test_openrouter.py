
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# OpenRouter client
openrouter_key = os.getenv("OPENROUTER_API_KEY")

if not openrouter_key:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_key
)

# Groq client
groq_key = os.getenv("GROQ_API_KEY")

if not groq_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

groq_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=groq_key
)

# All four project models
models = [
    {
        "name": "Nemotron 3 Ultra",
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "client": openrouter_client
    },
    {
        "name": "GPT-OSS-120B",
        "model": "openai/gpt-oss-120b",
        "client": groq_client
    },
    {
        "name": "Nemotron 3.5 Lightning",
        "model": "nvidia/nemotron-3.5-lightning:free",
        "client": openrouter_client
    },
    {
        "name": "Dots 3 Note Preview",
        "model": "dots-studio/dots-3-note-preview:free",
        "client": openrouter_client
    }
]

prompt = """
You are an expert code auditor.

Evaluate this Python function:

def add(a, b):
    return a + b

Explain whether it correctly adds two numbers.
Return a short explanation.
"""

print("=" * 60)
print("TESTING ALL FOUR LLM JUDGES")
print("=" * 60)

for model_info in models:
    print(f"\nTesting: {model_info['name']}")
    print(f"Model ID: {model_info['model']}")

    try:
        response = model_info["client"].chat.completions.create(
            model=model_info["model"],
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.1
        )

        if not response.choices:
            print("FAILED: No response choices returned.")
            continue

        choice = response.choices[0]

        print("Status: SUCCESS")
        print("Finish reason:", choice.finish_reason)
        print("Response:", choice.message.content)
        print("Usage:", response.usage)

    except Exception as error:
        print("Status: FAILED")
        print("Error:", str(error))
        print("Status code:", getattr(error, "status_code", None))

print("\n" + "=" * 60)
print("FOUR-MODEL CONNECTION TEST COMPLETED")
print("=" * 60)
