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


def chat(prompt: str):
    response = client.responses.create(
        model="llama-3.1-8b-instant", input=prompt, max_output_tokens=500
    )

    print("RESPONSE:", response.output_text)
    print("TOKENS:", response.usage.output_tokens)  # type: ignore


prompts = [
    "Tell me about machine learning",
    """
Fix this code

```py
def add_numbers(a, b)
    return a + b

print(add_numbers(5))
```
""".strip(),
    """
Summarize this:

Once upon a time, in a cozy forest, lived a little squirrel named Pip. Pip was very busy gathering shiny acorns for the winter, but he always hid them in different secret spots. One sunny afternoon, Pip realized he couldn't remember where he had hidden any of his treats! He ran around the woods, looking very sad and confused. Suddenly, his best friend Bella the Bunny hopped over and asked what was wrong. When Pip explained his problem, Bella didn't just laugh; she immediately called their other forest friends to help. Together, the birds, frogs, and hedgehogs searched high and low, eventually finding all of Pip's hidden acorns buried under a big oak tree. Pip learned that asking for help from friends makes every problem disappear!
""".strip(),
]

better_prompts = [
    """
Explain machine learning in 4 sentences, focusing on:

1. What it is
2. Why it's used for
3. use cases
4. Why its in trend
""".strip(),
    """
Fix all the errors in the following code:

```py
def add_numbers(a, b)
    return a + b

print(add_numbers(5))
```

List all errors in 4 parts: 
1. old code
2. error class and its name
3. Why its needed to be fixed
4. new code.
""".strip(),
    """
Summarize the following text in 3 clear and concise sentences, capturing the key ideas without missing critical points. Ensure the summary is easy to understand and avoids excessive detail.

TEXT:
Once upon a time, in a cozy forest, lived a little squirrel named Pip. Pip was very busy gathering shiny acorns for the winter, but he always hid them in different secret spots. One sunny afternoon, Pip realized he couldn't remember where he had hidden any of his treats! He ran around the woods, looking very sad and confused. Suddenly, his best friend Bella the Bunny hopped over and asked what was wrong. When Pip explained his problem, Bella didn't just laugh; she immediately called their other forest friends to help. Together, the birds, frogs, and hedgehogs searched high and low, eventually finding all of Pip's hidden acorns buried under a big oak tree. Pip learned that asking for help from friends makes every problem disappear!
""".strip(),
]


def main():
    for i in range(3):
        print("=== Prompt Comparison ===")
        print()
        print("Original:", prompts[i])
        print("Improved:", better_prompts[i])
        print()
        print("Results:")
        chat(prompt=prompts[i])
        chat(prompt=better_prompts[i])


if __name__ == "__main__":
    main()
