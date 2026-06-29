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

AI_ROLES = {
    "coding_tutor": {
        "description": "Explains programming concepts to beginners",
        "prompt_template": (
            "You are a coding tutor. Explain the following programming concept "
            "in simple terms with examples suitable for a beginner:\n\n{input}"
        ),
    },
    "business_analyst": {
        "description": "Analyzes business problems",
        "prompt_template": (
            "You are a business analyst. Analyze the following business problem, "
            "identify challenges, and suggest actionable recommendations:\n\n{input}"
        ),
    },
    "creative_writer": {
        "description": "Helps with creative writing",
        "prompt_template": (
            "You are a creative writer. Help expand, improve, or generate creative "
            "content based on the following idea:\n\n{input}"
        ),
    },
    "data_scientist": {
        "description": "Explains data science concepts",
        "prompt_template": (
            "You are a data scientist. Explain the following data science concept "
            "clearly, including practical examples and use cases:\n\n{input}"
        ),
    },
    "technical_writer": {
        "description": "Creates technical documentation",
        "prompt_template": (
            "You are a technical writer. Create clear, structured technical "
            "documentation for the following topic:\n\n{input}"
        ),
    },
}


def chat(prompt: str) -> str:
    response = client.responses.create(
        model="llama-3.1-8b-instant", input=prompt, max_output_tokens=500
    )

    return response.output_text


def generate_role_prompt(role: str, user_input: str) -> str:
    return AI_ROLES[role]["prompt_template"].format(input=user_input)


def test_roles():
    test_input = "Explain machine learning"

    print("=== Role-Based Prompts ===")
    print("Input:", test_input)
    for role in AI_ROLES.keys():
        prompt = generate_role_prompt(role, test_input)
        response = chat(prompt)

        print()
        print(f"{role}:")
        print(response)


def main():
    test_roles()


if __name__ == "__main__":
    main()
