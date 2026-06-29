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

TEMPLATES = {
    "text_classification": """
Task: Classify customer reviews as positive, negative, or neutral. Return only the label and dont include any other text like reasoning or "LABEL:" prefix in your response.

Examples:
Review: "Amazing product, works perfectly!"
Label: Positive

Review: "It is okay, nothing special."
Label: Neutral

Review: "Terrible quality, broke in one day."
Label: Negative

Review: "Fast delivery and great packaging."
Label: Positive

Now classify:
Review: {user_input}
Label:
""",
    "format_conversion": """
Task: Convert informal text into formal business language. Return only the Output and dont include any other text like reasoning or "Output:" prefix in your response.

Examples:
Input: "Can you send me the report ASAP?"
Output: "Could you please send me the report at your earliest convenience?"

Input: "We gotta fix this issue quickly."
Output: "We need to resolve this issue promptly."

Input: "Thanks for helping me out."
Output: "Thank you for your assistance."

Now convert:
Input: {user_input}
Output:
""",
    "information_extraction": """
Task: Extract names, dates, and locations. Return only the Output and dont include any other text like reasoning or "Output:" prefix in your response.

Examples:
Text: "John visited Paris on March 5, 2024."
Output: Name=John, Date=March 5, 2024, Location=Paris

Text: "Sarah attended the meeting in London on June 12."
Output: Name=Sarah, Date=June 12, Location=London

Text: "Michael moved to New York in 2021."
Output: Name=Michael, Date=2021, Location=New York

Now extract:
Text: {user_input}
Output:
""",
    "code_translation": """
Task: Convert Python code to pseudocode. Return only the pseudocode.

Examples:
Python:
for i in range(3):
    print(i)

Pseudocode:
Repeat 3 times:
    Print current number

Python:
x = 5
if x > 3:
    print("High")

Pseudocode:
Set x to 5
If x is greater than 3:
    Print "High"

Python:
{user_input}

Pseudocode:
""",
}


def chat(prompt: str) -> str:
    response = client.responses.create(
        model="llama-3.1-8b-instant", input=prompt, max_output_tokens=500
    )

    return response.output_text


def generate_few_shot_prompt(task: str, user_input: str) -> str:
    return TEMPLATES[task].format(user_input=user_input)


def main():
    test_inputs = {
        "text_classification": "The service was slow, but the staff were polite.",
        "format_conversion": "Hey team, we need to finish this project fast or we'll miss the deadline.",
        "information_extraction": "Emily Johnson will attend the conference in Berlin on September 18, 2026.",
        "code_translation": """
numbers = [2, 4, 6]

for n in numbers:
    if n > 3:
        print(n)
""",
    }

    for task, query in test_inputs.items():
        print()
        print("=" * 20)
        print("TASK:", task)
        print("PROMPT:", query)
        print()
        print("RESPONSE:", chat(generate_few_shot_prompt(task, query)))
        print("=" * 20)
        print()


if __name__ == "__main__":
    main()
