import openai
import os
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("Api key not provided")
    exit()

client = openai.OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

COT_PROMPT_TEMPLATE = """Solve the following problem step by step.

Problem: {problem}

Let's think through this step by step:
1. First, identify what we need to find
2. List the information we have
3. Determine the approach
4. Solve step by step
5. Verify the answer

Solution:"""


def chat(prompt: str) -> str:
    response = client.responses.create(
        model="llama-3.1-8b-instant", input=prompt, max_output_tokens=500
    )

    return response.output_text


def generate_few_shot_prompt(user_input: str) -> str:
    return COT_PROMPT_TEMPLATE.format(problem=user_input)


def main():
    test_problems = {
        "math": "A train travels 60 km in 1 hour. How far in 3.5 hours?",
        "logic": "Tom is taller than Jerry. Jerry is taller than Sam. Who is shortest?",
        "debugging": """
def find_sum(numbers):
    total = 0
    for i in range(len(numbers) + 1):
        total += numbers[i]
    return total
""",
        "decision": "Should a startup prioritize product quality or marketing?",
    }

    print("=== Chain-of-Thought Solver ===")
    print()

    for problem_type, problem in test_problems.items():
        print()
        print("=" * 20)
        print("PROBLEM TYPE:", problem_type)
        print("PROMPT:", problem)
        print()
        print("RESPONSE:", chat(generate_few_shot_prompt(problem)))
        print("=" * 20)
        print()


if __name__ == "__main__":
    main()
