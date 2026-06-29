import os
import json
import re
from datetime import datetime
from dataclasses import dataclass, asdict
import openai
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("API key not provided. Please set GROQ_API_KEY in your environment or .env file.")
    exit(1)

PROMPTS_FILE = "prompts.json"
SAVED_PROMPTS_FILE = "saved_prompts.json"


class Config:
    DEFAULT_MODEL = "llama-3.1-8b-instant"
    DEFAULT_TEMP = 0.7
    DEFAULT_MAX_TOKENS = 200
    DEFAULT_TOP_P = 1.0
    SUPPORTED_MODELS = ["llama-3.1-8b-instant", "openai/gpt-oss-120b"]
    MODEL_COST = {
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    }

    @classmethod
    def estimate_cost(
        cls, model: str, prompt_tokens: int, completion_tokens: int
    ) -> float:
        cost_info = cls.MODEL_COST.get(model, {"input": 0.0, "output": 0.0})
        cost: float = cost_info["input"] * (prompt_tokens / 1_000_000) + cost_info["output"] * (
            completion_tokens / 1_000_000
        )
        return cost


@dataclass
class ResponseRecord:
    prompt: str
    response: str
    model: str
    temperature: float
    max_tokens: int
    top_p: float
    prompt_tokens: int
    completion_tokens: int
    timestamp: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost(self) -> float:
        return Config.estimate_cost(
            self.model, self.prompt_tokens, self.completion_tokens
        )


class LLMClient:
    def __init__(
        self, api_key: str, base_url: str = "https://api.groq.com/openai/v1"
    ) -> None:
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self,
        prompt: str,
        model: str = Config.DEFAULT_MODEL,
        temperature: float = Config.DEFAULT_TEMP,
        max_tokens: int = Config.DEFAULT_MAX_TOKENS,
        top_p: float = Config.DEFAULT_TOP_P,
    ) -> ResponseRecord:
        try:
            response = self.client.responses.create(
                input=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_tokens,
                top_p=top_p,
            )

            return ResponseRecord(
                prompt=prompt,
                response=response.output_text,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                prompt_tokens=response.usage.input_tokens,  # type: ignore
                completion_tokens=response.usage.output_tokens,  # type: ignore
                timestamp=datetime.now().isoformat(),
            )
        except Exception as e:
            raise RuntimeError(f"LLM request failed: {e}")


class PresetManager:
    def __init__(self, filepath=PROMPTS_FILE):
        self.filepath = filepath
        self.roles = {}
        self.few_shot_templates = {}
        self.cot_templates = {}
        self.rag_templates = {}
        self.prompt_library = []
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    data = json.load(f)
                    self.roles = data.get("roles", {})
                    self.few_shot_templates = data.get("few_shot_templates", {})
                    self.cot_templates = data.get("cot_templates", {})
                    self.rag_templates = data.get("rag_templates", {})
                    self.prompt_library = data.get("prompt_library", [])
            except Exception as e:
                print(f"Warning: Error loading {self.filepath} ({e}). Using default presets.")
                self.load_defaults()
        else:
            self.load_defaults()

    def load_defaults(self):
        self.roles = {
            "coding_tutor": {
                "name": "Coding Tutor",
                "description": "Explains programming concepts to beginners",
                "prompt_template": "You are a coding tutor. Explain the following programming concept in simple terms with examples suitable for a beginner:\n\n{input}"
            },
            "business_analyst": {
                "name": "Business Analyst",
                "description": "Analyzes business problems",
                "prompt_template": "You are a business analyst. Analyze the following business problem, identify challenges, and suggest actionable recommendations:\n\n{input}"
            },
            "creative_writer": {
                "name": "Creative Writer",
                "description": "Helps with creative writing",
                "prompt_template": "You are a creative writer. Help expand, improve, or generate creative content based on the following idea:\n\n{input}"
            },
            "data_scientist": {
                "name": "Data Scientist",
                "description": "Explains data science concepts",
                "prompt_template": "You are a data scientist. Explain the following data science concept clearly, including practical examples and use cases:\n\n{input}"
            },
            "technical_writer": {
                "name": "Technical Writer",
                "description": "Creates technical documentation",
                "prompt_template": "You are a technical writer. Create clear, structured technical documentation for the following topic:\n\n{input}"
            }
        }
        self.few_shot_templates = {
            "text_classification": {
                "name": "Text Classification",
                "description": "Classify reviews into positive, negative, or neutral",
                "template": "Task: Classify customer reviews as positive, negative, or neutral. Return only the label and dont include any other text like reasoning or \"LABEL:\" prefix in your response.\n\nExamples:\nReview: \"Amazing product, works perfectly!\"\nLabel: Positive\n\nReview: \"It is okay, nothing special.\"\nLabel: Neutral\n\nReview: \"Terrible quality, broke in one day.\"\nLabel: Negative\n\nReview: \"Fast delivery and great packaging.\"\nLabel: Positive\n\nNow classify:\nReview: {user_input}\nLabel:"
            },
            "format_conversion": {
                "name": "Format Conversion (Informal to Formal)",
                "description": "Convert informal language to formal business language",
                "template": "Task: Convert informal text into formal business language. Return only the Output and dont include any other text like reasoning or \"Output:\" prefix in your response.\n\nExamples:\nInput: \"Can you send me the report ASAP?\"\nOutput: \"Could you please send me the report at your earliest convenience?\"\n\nInput: \"We gotta fix this issue quickly.\"\nOutput: \"We need to resolve this issue promptly.\"\n\nInput: \"Thanks for helping me out.\"\nOutput: \"Thank you for your assistance.\"\n\nNow convert:\nInput: {user_input}\nOutput:"
            }
        }
        self.cot_templates = {
            "standard_cot": {
                "name": "Standard Chain of Thought",
                "description": "Guides the model to solve a problem step-by-step with verification",
                "template": "Solve the following problem step by step.\n\nProblem: {problem}\n\nLet's think through this step by step:\n1. First, identify what we need to find\n2. List the information we have\n3. Determine the approach\n4. Solve step by step\n5. Verify the answer\n\nSolution:"
            }
        }
        self.rag_templates = {
            "standard_rag": {
                "name": "Standard RAG Prompt",
                "description": "Answers questions based only on the provided context",
                "template": "You are an expert AI research assistant.\n\nYour task is to answer the user's question using ONLY the provided context.\n\nINSTRUCTIONS:\n1. Carefully analyze all provided documents before answering.\n2. Use only information present in the context.\n3. Do NOT hallucinate or invent facts.\n4. If the answer is not available in the context, explicitly say:\n   \"The provided documents do not contain enough information.\"\n5. Format the response as: {format_type}\n6. Keep the answer accurate, concise, and well-structured.\n{citation_instruction}\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nRESPONSE:\n"
            }
        }

    def save(self):
        data = {
            "roles": self.roles,
            "few_shot_templates": self.few_shot_templates,
            "cot_templates": self.cot_templates,
            "rag_templates": self.rag_templates,
            "prompt_library": self.prompt_library
        }
        try:
            with open(self.filepath, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving presets to {self.filepath}: {e}")


class SavedPromptsManager:
    def __init__(self, filepath=SAVED_PROMPTS_FILE):
        self.filepath = filepath
        self.saved_runs = []
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    self.saved_runs = json.load(f)
            except Exception as e:
                print(f"Warning: Error loading {self.filepath} ({e}).")
                self.saved_runs = []
        else:
            self.saved_runs = []

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.saved_runs, f, indent=2)
        except Exception as e:
            print(f"Error saving prompt runs to {self.filepath}: {e}")

    def add_run(self, name, category, prompt, response, temperature, max_tokens, tokens, rating, extra=None):
        run = {
            "name": name,
            "category": category,
            "prompt": prompt,
            "response": response,
            "parameters": {
                "temperature": temperature,
                "max_tokens": max_tokens
            },
            "tokens": tokens,
            "rating": rating,
            "timestamp": datetime.now().isoformat()
        }
        if extra:
            run.update(extra)
        self.saved_runs.append(run)
        self.save()
        print(f"Successfully saved to {self.filepath}")


class RAGPromptBuilder:
    PROMPT_TEMPLATE = """
You are an expert AI research assistant.

Your task is to answer the user's question using ONLY the provided context.

INSTRUCTIONS:
1. Carefully analyze all provided documents before answering.
2. Use only information present in the context.
3. Do NOT hallucinate or invent facts.
4. If the answer is not available in the context, explicitly say:
   "The provided documents do not contain enough information."
5. Format the response as: {format_type}
6. Keep the answer accurate, concise, and well-structured.
{citation_instruction}

CONTEXT:
{context}

QUESTION:
{question}

RESPONSE:
""".strip()

    CITATION_INSTRUCTION = (
        "7. Cite sources using [Document X] after each factual claim."
    )

    def __init__(self) -> None:
        self.documents: list[str] = list()
        self.query: str = str()
        self.format_type: str = "paragraph"
        self.citations: bool = False

    def add_context(self, documents: list[str]):
        self.documents.extend(documents)

    def set_question(self, question: str):
        self.query = question

    def set_format(self, format_type: str):
        self.format_type = format_type

    def enable_citations(self, enable: bool):
        self.citations = enable

    def build(self) -> str:
        return RAGPromptBuilder.PROMPT_TEMPLATE.format(
            format_type=self.format_type,
            citation_instruction=(
                RAGPromptBuilder.CITATION_INSTRUCTION if self.citations else ""
            ),
            context="\n".join(
                [
                    f"Document {i}: {document}"
                    for i, document in enumerate(self.documents)
                ]
            ),
            question=self.query,
        )


def get_valid_int(prompt, min_val, max_val, default=None):
    while True:
        try:
            val_str = input(prompt).strip()
            if default is not None and not val_str:
                return default
            value = int(val_str)
            if min_val <= value <= max_val:
                return value
            print(f"Enter between {min_val} and {max_val}")
        except ValueError:
            print("Invalid input")


def get_valid_float(prompt, min_val, max_val, default=None):
    while True:
        try:
            val_str = input(prompt).strip()
            if default is not None and not val_str:
                return default
            value = float(val_str)
            if min_val <= value <= max_val:
                return value
            print(f"Enter between {min_val} and {max_val}")
        except ValueError:
            print("Invalid input")


def get_prompt_without_examples(template: str) -> str:
    if "Examples:" in template:
        parts = template.split("Examples:")
        prefix = parts[0].strip()
        
        suffix = ""
        for keyword in ["Now classify:", "Now convert:", "Now extract:", "Python:", "Now process:"]:
            if keyword in parts[1]:
                suffix = parts[1].split(keyword)[-1]
                suffix = f"{keyword}\n{suffix.strip()}"
                break
        if not suffix:
            blocks = [b.strip() for b in parts[1].split("\n\n") if b.strip()]
            if blocks:
                suffix = blocks[-1]
            else:
                suffix = parts[1].strip()
        return f"{prefix}\n\n{suffix}"
    return template


def add_example_to_template(template: str, ex_in: str, ex_out: str) -> str:
    idx = template.rfind("{user_input}")
    if idx != -1:
        pre_idx = template.rfind("\n\n", 0, idx)
        if pre_idx != -1:
            first_part = template[:pre_idx]
            second_part = template[pre_idx:]
            
            new_ex = ""
            if "Review:" in first_part:
                new_ex = f"\n\nReview: \"{ex_in}\"\nLabel: {ex_out}"
            elif "Text:" in first_part:
                new_ex = f"\n\nText: \"{ex_in}\"\nOutput: {ex_out}"
            elif "Python:" in first_part:
                new_ex = f"\n\nPython:\n{ex_in}\n\nPseudocode:\n{ex_out}"
            else:
                new_ex = f"\n\nInput: \"{ex_in}\"\nOutput: {ex_out}"
            return first_part + new_ex + second_part
    return template + f"\n\nInput: \"{ex_in}\"\nOutput: {ex_out}"


class Playground:
    def __init__(self) -> None:
        self.client = LLMClient(GROQ_API_KEY)
        self.preset_manager = PresetManager()
        self.saved_prompts_manager = SavedPromptsManager()

    def show_main_menu(self):
        print()
        print("=== Prompt Engineering Playground ===")
        print("1. Basic Prompt Tester")
        print("2. Role-Based Prompts")
        print("3. Few-Shot Learning")
        print("4. Chain-of-Thought")
        print("5. RAG Prompt Builder")
        print("6. Prompt Comparison Tool")
        print("7. Save/Load Prompts")
        print("8. Exit")
        print()

    def run(self):
        print("Welcome to the Prompt Engineering Playground!")
        print("Experiment with different prompt engineering techniques interactively.")
        while True:
            try:
                self.show_main_menu()
                choice = input("Choose option: ").strip()
                
                if choice == "1":
                    self.basic_prompt_tester()
                elif choice == "2":
                    self.role_based_prompts()
                elif choice == "3":
                    self.few_shot_learning()
                elif choice == "4":
                    self.chain_of_thought()
                elif choice == "5":
                    self.rag_prompt_builder()
                elif choice == "6":
                    self.prompt_comparison_tool()
                elif choice == "7":
                    self.save_load_prompts_menu()
                elif choice == "8":
                    print("\nExiting Prompt Engineering Playground... Goodbye!")
                    break
                else:
                    print("Invalid choice. Please select 1-8.")
            except KeyboardInterrupt:
                print("\n\nInterrupted by user. Exiting...")
                break
            except Exception as e:
                print(f"\nAn error occurred: {e}")

    # --- FEATURE 1: Basic Prompt Tester ---
    def basic_prompt_tester(self):
        print("\n=== Basic Prompt Tester ===")
        prompt = input("Enter your prompt: ").strip()
        if not prompt:
            print("Prompt cannot be empty.")
            return

        temp = get_valid_float("Temperature [0.7]: ", 0.0, 2.0, default=0.7)
        max_tokens = get_valid_int("Max tokens [200]: ", 50, 1000, default=200)

        while True:
            print("\n[Processing...]\n")
            try:
                record = self.client.generate(prompt=prompt, temperature=temp, max_tokens=max_tokens)
                print("Response:")
                print(record.response)
                print()
                print(f"Tokens: {record.total_tokens}")
            except Exception as e:
                print(f"LLM generation failed: {e}")
                return

            rating = get_valid_int("Rate this response (1-5): ", 1, 5)

            # Sub-menu
            print("\n[1] Try different parameters")
            print("[2] Save this prompt")
            print("[3] Compare with another prompt")
            print("[4] Main menu")
            
            choice = input("Choose option: ").strip()
            if choice == "1":
                temp = get_valid_float("Temperature [0.7]: ", 0.0, 2.0, default=0.7)
                max_tokens = get_valid_int("Max tokens [200]: ", 50, 1000, default=200)
                continue
            elif choice == "2":
                name = input("Enter a name/title for this prompt: ").strip()
                category = input("Enter category: ").strip()
                self.saved_prompts_manager.add_run(
                    name=name,
                    category=category,
                    prompt=prompt,
                    response=record.response,
                    temperature=temp,
                    max_tokens=max_tokens,
                    tokens=record.total_tokens,
                    rating=rating
                )
                break
            elif choice == "3":
                self.prompt_comparison_tool(initial_prompt=prompt, initial_record=record, initial_rating=rating)
                break
            else:
                break

    # --- FEATURE 2: Role-Based Prompts ---
    def role_based_prompts(self):
        while True:
            print("\n=== Role-Based Prompts ===")
            roles = self.preset_manager.roles
            role_keys = list(roles.keys())
            
            for i, r_key in enumerate(role_keys, start=1):
                role = roles[r_key]
                print(f"{i}. {role.get('name', r_key)}: {role.get('description', '')}")
            
            print("C. Create custom role")
            print("B. Back to main menu")
            
            choice = input("Select a role, 'C', or 'B': ").strip()
            
            if choice.upper() == "B":
                break
            elif choice.upper() == "C":
                role_id = input("Enter unique ID for the role (e.g., translator): ").strip().lower()
                if not role_id or role_id in roles:
                    print("Invalid or duplicate ID.")
                    continue
                role_name = input("Enter role name (e.g., French Translator): ").strip()
                description = input("Enter role description: ").strip()
                prompt_template = input("Enter template (must contain '{input}'): ").strip()
                
                if "{input}" not in prompt_template:
                    print("Warning: Template must contain '{input}'. Appending it to the end.")
                    prompt_template += "\n\n{input}"
                
                roles[role_id] = {
                    "name": role_name,
                    "description": description,
                    "prompt_template": prompt_template
                }
                self.preset_manager.save()
                print("Custom role created and saved!")
            else:
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(role_keys):
                        selected_key = role_keys[idx]
                        role = roles[selected_key]
                        
                        user_input = input("\nEnter your input: ").strip()
                        prompt = role["prompt_template"].format(input=user_input)
                        
                        while True:
                            print("\nOptions:")
                            print("[1] Run with this role")
                            print("[2] View prompt template")
                            print("[3] Select different role")
                            role_opt = input("Choose option: ").strip()
                            
                            if role_opt == "1":
                                print("\n[Processing...]\n")
                                record = self.client.generate(prompt=prompt)
                                print("Response:")
                                print(record.response)
                                print()
                                print(f"Tokens: {record.total_tokens}")
                                
                                rating = get_valid_int("Rate this response (1-5): ", 1, 5)
                                save_choice = input("Save this prompt and response? (y/n): ").strip().lower()
                                if save_choice == 'y':
                                    name = input("Enter name/title: ").strip()
                                    category = role.get("name", "Role-Based")
                                    self.saved_prompts_manager.add_run(
                                        name=name,
                                        category=category,
                                        prompt=prompt,
                                        response=record.response,
                                        temperature=Config.DEFAULT_TEMP,
                                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                                        tokens=record.total_tokens,
                                        rating=rating,
                                        extra={"role_used": selected_key}
                                    )
                                break
                            elif role_opt == "2":
                                print("\nTemplate:")
                                print(role["prompt_template"])
                            else:
                                break
                    else:
                        print("Invalid selection.")
                except ValueError:
                    print("Invalid input.")

    # --- FEATURE 3: Few-Shot Learning ---
    def few_shot_learning(self):
        while True:
            print("\n=== Few-Shot Learning ===")
            templates = self.preset_manager.few_shot_templates
            temp_keys = list(templates.keys())
            
            for i, t_key in enumerate(temp_keys, start=1):
                temp = templates[t_key]
                print(f"{i}. {temp.get('name', t_key)}: {temp.get('description', '')}")
                
            print("C. Create custom few-shot template")
            print("B. Back to main menu")
            
            choice = input("Select a template, 'C', or 'B': ").strip()
            
            if choice.upper() == "B":
                break
            elif choice.upper() == "C":
                temp_id = input("Enter unique ID for the template (e.g., sentiment): ").strip().lower()
                if not temp_id or temp_id in templates:
                    print("Invalid or duplicate ID.")
                    continue
                temp_name = input("Enter template name: ").strip()
                description = input("Enter description: ").strip()
                task_desc = input("Enter task description (e.g. Classify sentiment as joy/anger): ").strip()
                
                examples = []
                print("\nAdd examples (leave Input blank to finish):")
                while True:
                    ex_in = input("Example Input: ").strip()
                    if not ex_in:
                        break
                    ex_out = input("Example Output: ").strip()
                    examples.append((ex_in, ex_out))
                
                template_str = f"Task: {task_desc}\n\nExamples:\n"
                for ex_in, ex_out in examples:
                    template_str += f"Input: \"{ex_in}\"\nOutput: {ex_out}\n\n"
                template_str += "Now process:\nInput: {user_input}\nOutput:"
                
                templates[temp_id] = {
                    "name": temp_name,
                    "description": description,
                    "template": template_str
                }
                self.preset_manager.save()
                print("Custom few-shot template saved!")
            else:
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(temp_keys):
                        selected_key = temp_keys[idx]
                        template_data = templates[selected_key]
                        
                        while True:
                            print(f"\nSelected Template: {template_data['name']}")
                            print("[1] Test with new input")
                            print("[2] Add a new example interactively")
                            print("[3] Compare results with/without examples")
                            print("[4] Save template / example sets")
                            print("[5] Back to few-shot menu")
                            
                            fs_choice = input("Choose option: ").strip()
                            
                            if fs_choice == "1":
                                user_input = input("\nEnter your input: ").strip()
                                prompt = template_data["template"].format(user_input=user_input)
                                print("\n[Processing...]\n")
                                record = self.client.generate(prompt=prompt)
                                print("Response:")
                                print(record.response)
                                print()
                                print(f"Tokens: {record.total_tokens}")
                                
                                rating = get_valid_int("Rate this response (1-5): ", 1, 5)
                                save_choice = input("Save this prompt run? (y/n): ").strip().lower()
                                if save_choice == 'y':
                                    name = input("Enter name/title: ").strip()
                                    self.saved_prompts_manager.add_run(
                                        name=name,
                                        category=template_data.get('name', 'Few-Shot'),
                                        prompt=prompt,
                                        response=record.response,
                                        temperature=Config.DEFAULT_TEMP,
                                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                                        tokens=record.total_tokens,
                                        rating=rating
                                    )
                            elif fs_choice == "2":
                                ex_in = input("New Example Input: ").strip()
                                ex_out = input("New Example Output: ").strip()
                                if ex_in and ex_out:
                                    template_data["template"] = add_example_to_template(
                                        template_data["template"], ex_in, ex_out
                                    )
                                    print("Example added to current session template.")
                            elif fs_choice == "3":
                                user_input = input("\nEnter your input: ").strip()
                                full_prompt = template_data["template"].format(user_input=user_input)
                                direct_prompt = get_prompt_without_examples(template_data["template"]).format(user_input=user_input)
                                
                                print("\n[Running WITHOUT examples...]")
                                rec_without = self.client.generate(prompt=direct_prompt)
                                print("Response (No Examples):")
                                print(rec_without.response)
                                print(f"Tokens: {rec_without.total_tokens}")
                                
                                print("\n[Running WITH examples...]")
                                rec_with = self.client.generate(prompt=full_prompt)
                                print("Response (With Examples):")
                                print(rec_with.response)
                                print(f"Tokens: {rec_with.total_tokens}")
                                
                                print("\n=== Comparison Results ===")
                                print(f"Without Examples - Tokens: {rec_without.total_tokens}")
                                print(f"With Examples    - Tokens: {rec_with.total_tokens}")
                                
                                rating_without = get_valid_int("Rate WITHOUT examples response (1-5): ", 1, 5)
                                rating_with = get_valid_int("Rate WITH examples response (1-5): ", 1, 5)
                                
                                save_choice = input("Save these comparison results? (y/n): ").strip().lower()
                                if save_choice == 'y':
                                    name = input("Enter name/title for comparison: ").strip()
                                    self.saved_prompts_manager.add_run(
                                        name=name,
                                        category="Few-Shot Comparison",
                                        prompt=user_input,
                                        response=f"With: {rec_with.response}\n\nWithout: {rec_without.response}",
                                        temperature=Config.DEFAULT_TEMP,
                                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                                        tokens=rec_without.total_tokens + rec_with.total_tokens,
                                        rating=(rating_without + rating_with) / 2,
                                        extra={
                                            "rating_without": rating_without,
                                            "rating_with": rating_with,
                                            "response_without": rec_without.response,
                                            "response_with": rec_with.response
                                        }
                                    )
                            elif fs_choice == "4":
                                self.preset_manager.save()
                                print("Template changes successfully saved to prompts.json!")
                            else:
                                break
                    else:
                        print("Invalid selection.")
                except ValueError:
                    print("Invalid input.")

    # --- FEATURE 4: Chain-of-Thought ---
    def chain_of_thought(self):
        print("\n=== Chain-of-Thought Solver ===")
        problem = input("Enter a problem/question to solve: ").strip()
        if not problem:
            print("Problem cannot be empty.")
            return

        cot_template = self.preset_manager.cot_templates.get(
            "standard_cot", 
            {
                "template": "Solve the following problem step by step.\n\nProblem: {problem}\n\nLet's think through this step by step:\n1. First, identify what we need to find\n2. List the information we have\n3. Determine the approach\n4. Solve step by step\n5. Verify the answer\n\nSolution:"
            }
        )["template"]

        while True:
            print("\nOptions:")
            print("[1] Run with Chain-of-Thought (CoT)")
            print("[2] Run Direct Answer (no reasoning)")
            print("[3] Compare side-by-side (CoT vs Direct)")
            print("[4] Back to main menu")
            
            choice = input("Choose option: ").strip()
            
            if choice == "1":
                prompt = cot_template.format(problem=problem)
                print("\n[Processing CoT...]\n")
                record = self.client.generate(prompt=prompt)
                print("Response:")
                print(record.response)
                print()
                print(f"Tokens: {record.total_tokens}")
                
                # Extract and highlight reasoning steps
                steps = []
                for line in record.response.split("\n"):
                    stripped = line.strip()
                    if re.match(r"^(\d+[\.\)\-]|Step\s*\d+|[•\-\*])", stripped, re.IGNORECASE):
                        steps.append(stripped)
                
                if steps:
                    print("\n=== Extracted Reasoning Steps ===")
                    for step in steps:
                        print(f"  {step}")
                
                rating = get_valid_int("\nRate this response (1-5): ", 1, 5)
                save = input("Save this response? (y/n): ").strip().lower()
                if save == 'y':
                    name = input("Enter name/title: ").strip()
                    self.saved_prompts_manager.add_run(
                        name=name,
                        category="Chain-of-Thought",
                        prompt=prompt,
                        response=record.response,
                        temperature=Config.DEFAULT_TEMP,
                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                        tokens=record.total_tokens,
                        rating=rating,
                        extra={"extracted_steps": steps}
                    )
            elif choice == "2":
                prompt = f"Solve the following problem. Provide only the final answer without any step-by-step reasoning.\n\nProblem: {problem}\n\nAnswer:"
                print("\n[Processing Direct...]\n")
                record = self.client.generate(prompt=prompt)
                print("Response:")
                print(record.response)
                print()
                print(f"Tokens: {record.total_tokens}")
                
                rating = get_valid_int("Rate this response (1-5): ", 1, 5)
                save = input("Save this response? (y/n): ").strip().lower()
                if save == 'y':
                    name = input("Enter name/title: ").strip()
                    self.saved_prompts_manager.add_run(
                        name=name,
                        category="Direct Problem Solving",
                        prompt=prompt,
                        response=record.response,
                        temperature=Config.DEFAULT_TEMP,
                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                        tokens=record.total_tokens,
                        rating=rating
                    )
            elif choice == "3":
                prompt_cot = cot_template.format(problem=problem)
                prompt_direct = f"Solve the following problem. Provide only the final answer without any step-by-step reasoning.\n\nProblem: {problem}\n\nAnswer:"
                
                print("\n[Running Direct Answer...]")
                rec_direct = self.client.generate(prompt=prompt_direct)
                print("Response (Direct):")
                print(rec_direct.response)
                
                print("\n[Running Chain-of-Thought...]")
                rec_cot = self.client.generate(prompt=prompt_cot)
                print("Response (CoT):")
                print(rec_cot.response)
                
                print("\n=== Comparison Summary ===")
                print(f"Direct Response Tokens: {rec_direct.total_tokens}")
                print(f"CoT Response Tokens:    {rec_cot.total_tokens}")
                
                rating_direct = get_valid_int("\nRate DIRECT response (1-5): ", 1, 5)
                rating_cot = get_valid_int("Rate CoT response (1-5): ", 1, 5)
                
                save = input("Save comparison results? (y/n): ").strip().lower()
                if save == 'y':
                    name = input("Enter name/title for comparison: ").strip()
                    self.saved_prompts_manager.add_run(
                        name=name,
                        category="CoT vs Direct Comparison",
                        prompt=problem,
                        response=f"CoT: {rec_cot.response}\n\nDirect: {rec_direct.response}",
                        temperature=Config.DEFAULT_TEMP,
                        max_tokens=Config.DEFAULT_MAX_TOKENS,
                        tokens=rec_direct.total_tokens + rec_cot.total_tokens,
                        rating=(rating_direct + rating_cot) / 2,
                        extra={
                            "rating_direct": rating_direct,
                            "rating_cot": rating_cot,
                            "response_direct": rec_direct.response,
                            "response_cot": rec_cot.response
                        }
                    )
            else:
                break

    # --- FEATURE 5: RAG Prompt Builder ---
    def rag_prompt_builder(self):
        builder = RAGPromptBuilder()
        
        while True:
            print("\n=== RAG Prompt Builder ===")
            print(f"Context documents: {len(builder.documents)}")
            print(f"Question: {builder.query or '[Not Set]'}")
            print(f"Format: {builder.format_type}")
            print(f"Citations: {'Enabled' if builder.citations else 'Disabled'}")
            print()
            print("[1] Add context documents")
            print("[2] Set question")
            print("[3] Configure options (format, citations)")
            print("[4] View generated prompt")
            print("[5] Generate and test prompt")
            print("[6] Save this template configuration")
            print("[7] Clear all settings")
            print("[8] Back to main menu")
            
            choice = input("Choose option: ").strip()
            
            if choice == "1":
                print("\nEnter context document text (press Enter on empty line to stop):")
                docs = []
                while True:
                    doc = input("> ").strip()
                    if not doc:
                        break
                    docs.append(doc)
                if docs:
                    builder.add_context(docs)
                    print(f"Added {len(docs)} documents.")
            elif choice == "2":
                question = input("\nEnter your question: ").strip()
                if question:
                    builder.set_question(question)
                    print("Question set!")
            elif choice == "3":
                fmt = input("Enter response format (e.g. paragraph, bullet points, JSON) [paragraph]: ").strip()
                builder.set_format(fmt if fmt else "paragraph")
                
                cite_str = input("Enable citations? (y/n) [n]: ").strip().lower()
                builder.enable_citations(cite_str == 'y')
                print("Configuration updated!")
            elif choice == "4":
                print("\n=== Built Prompt ===")
                print(builder.build())
                print("====================")
            elif choice == "5":
                if not builder.query:
                    print("Error: Question must be set before generating.")
                    continue
                prompt = builder.build()
                print("\n[Processing RAG...]\n")
                try:
                    record = self.client.generate(prompt=prompt)
                    print("Response:")
                    print(record.response)
                    print()
                    print(f"Tokens: {record.total_tokens}")
                    
                    rating = get_valid_int("Rate this response (1-5): ", 1, 5)
                    save = input("Save this RAG run? (y/n): ").strip().lower()
                    if save == 'y':
                        name = input("Enter name/title: ").strip()
                        self.saved_prompts_manager.add_run(
                            name=name,
                            category="RAG Response",
                            prompt=prompt,
                            response=record.response,
                            temperature=Config.DEFAULT_TEMP,
                            max_tokens=Config.DEFAULT_MAX_TOKENS,
                            tokens=record.total_tokens,
                            rating=rating,
                            extra={
                                "rag_question": builder.query,
                                "documents_count": len(builder.documents)
                            }
                        )
                except Exception as e:
                    print(f"RAG execution failed: {e}")
            elif choice == "6":
                # Save configuration as a RAG template
                template_name = input("Enter template name: ").strip()
                if template_name:
                    template_id = re.sub(r'\W+', '_', template_name.lower())
                    self.preset_manager.rag_templates[template_id] = {
                        "name": template_name,
                        "description": f"Saved RAG template with {len(builder.documents)} documents",
                        "template": builder.build()
                    }
                    self.preset_manager.save()
                    print("RAG template configuration saved to prompts.json!")
            elif choice == "7":
                builder = RAGPromptBuilder()
                print("Cleared all states.")
            else:
                break

    # --- FEATURE 6: Prompt Comparison Tool ---
    def prompt_comparison_tool(self, initial_prompt=None, initial_record=None, initial_rating=None):
        print("\n=== Prompt Comparison Tool ===")
        if initial_prompt:
            prompt = initial_prompt
            print(f"Comparing variations of: '{prompt}'")
        else:
            prompt = input("Enter the query/input to test: ").strip()
            if not prompt:
                print("Query cannot be empty.")
                return

        num_variations = get_valid_int("Enter number of prompt variations to test (2-5): ", 2, 5)
        
        variations = []
        print("\nEnter your prompt templates. Use '{input}' to mark where the query goes.")
        print("Example template: 'Explain {input} in 2 sentences.'")
        
        start_idx = 0
        if initial_prompt and initial_record:
            print("\nVariation #1 is prefilled from your last test.")
            print(f"Template #1: {initial_prompt}")
            variations.append(initial_prompt)
            start_idx = 1

        for i in range(start_idx, num_variations):
            var = input(f"Enter prompt template #{i+1}: ").strip()
            if not var:
                var = "{input}"
            variations.append(var)

        records = []
        for i, var in enumerate(variations):
            if i == 0 and initial_record:
                records.append((var, initial_record))
                continue

            # Format template with input
            if "{input}" in var:
                formatted_prompt = var.format(input=prompt)
            else:
                formatted_prompt = var
            
            print(f"\n[Running variation #{i+1}...]")
            try:
                record = self.client.generate(prompt=formatted_prompt)
                records.append((var, record))
                print(f"Response #{i+1}:")
                print(record.response)
                print("-" * 40)
            except Exception as e:
                print(f"Variation #{i+1} failed: {e}")
                return

        ratings = []
        for i in range(len(records)):
            if i == 0 and initial_rating is not None:
                print(f"Rating for variation #1 is prefilled: {initial_rating}")
                ratings.append(initial_rating)
                continue
            rating = get_valid_int(f"Rate response for variation #{i+1} (1-5): ", 1, 5)
            ratings.append(rating)

        # Print comparison summary table/sequentially
        print("\n=== Comparison Summary ===")
        for i, (var, record) in enumerate(records):
            print(f"\nVariation #{i+1}:")
            print(f"Template: {var}")
            snippet = record.response.replace("\n", " ")[:100]
            print(f"Response snippet: {snippet}...")
            print(f"Tokens: {record.total_tokens} | Rating: {ratings[i]}/5")

        save_choice = input("\nSave these comparison results to JSON? (y/n): ").strip().lower()
        if save_choice == 'y':
            name = input("Enter a name/title for this comparison: ").strip()
            category = input("Enter category: ").strip()
            
            comparison_details = {
                "query": prompt,
                "variations": [
                    {
                        "template": var,
                        "prompt": record.prompt,
                        "response": record.response,
                        "tokens": record.total_tokens,
                        "rating": ratings[idx]
                    }
                    for idx, (var, record) in enumerate(records)
                ]
            }
            
            self.saved_prompts_manager.add_run(
                name=name,
                category=category,
                prompt=prompt,
                response="[Multiple prompt comparison - see extra details]",
                temperature=Config.DEFAULT_TEMP,
                max_tokens=Config.DEFAULT_MAX_TOKENS,
                tokens=sum(rec[1].total_tokens for rec in records),
                rating=sum(ratings) / len(ratings),
                extra={"comparison_details": comparison_details}
            )

    # --- FEATURE 7: Save/Load Prompts ---
    def save_load_prompts_menu(self):
        while True:
            print("\n=== Save/Load Prompts ===")
            print("1. View all saved runs")
            print("2. Search saved runs")
            print("3. Filter saved runs by category")
            print("4. Import prompt runs from custom JSON")
            print("5. Export all prompt runs to custom JSON")
            print("6. Back to main menu")
            
            choice = input("Choose option: ").strip()
            
            if choice == "1":
                self.view_saved_runs(self.saved_prompts_manager.saved_runs)
            elif choice == "2":
                q = input("Enter search query: ").strip().lower()
                matches = []
                for r in self.saved_prompts_manager.saved_runs:
                    if (q in r.get("name", "").lower() or 
                        q in r.get("category", "").lower() or 
                        q in r.get("prompt", "").lower() or 
                        # Handle list or string responses
                        q in str(r.get("response", "")).lower()):
                        matches.append(r)
                print(f"\nFound {len(matches)} matching runs.")
                self.view_saved_runs(matches)
            elif choice == "3":
                categories = list(set(r.get("category", "General") for r in self.saved_prompts_manager.saved_runs))
                if not categories:
                    print("No categories found.")
                    continue
                print("\nCategories:")
                for i, cat in enumerate(categories, start=1):
                    print(f"{i}. {cat}")
                cat_idx = get_valid_int("Select category index: ", 1, len(categories)) - 1
                selected_cat = categories[cat_idx]
                matches = [r for r in self.saved_prompts_manager.saved_runs if r.get("category") == selected_cat]
                self.view_saved_runs(matches)
            elif choice == "4":
                filename = input("Enter import filename (JSON): ").strip()
                if os.path.exists(filename):
                    try:
                        with open(filename, "r") as f:
                            imported = json.load(f)
                            if isinstance(imported, list):
                                self.saved_prompts_manager.saved_runs.extend(imported)
                                self.saved_prompts_manager.save()
                                print(f"Successfully imported {len(imported)} runs.")
                            else:
                                print("Invalid file format. Must contain a JSON array of runs.")
                    except Exception as e:
                        print(f"Failed to import: {e}")
                else:
                    print("File does not exist.")
            elif choice == "5":
                filename = input("Enter export filename (JSON): ").strip()
                if filename:
                    try:
                        with open(filename, "w") as f:
                            json.dump(self.saved_prompts_manager.saved_runs, f, indent=2)
                        print(f"Successfully exported runs to {filename}.")
                    except Exception as e:
                        print(f"Failed to export: {e}")
            else:
                break

    def view_saved_runs(self, runs_list):
        if not runs_list:
            print("No saved runs to display.")
            return

        while True:
            print("\nSaved Runs:")
            for i, r in enumerate(runs_list, start=1):
                name = r.get("name", "Untitled")
                cat = r.get("category", "General")
                rating = r.get("rating", "Unrated")
                print(f"{i}. {name} | Category: {cat} | Rating: {rating}/5")
            
            print("\nSelect a run number to view details, or 0 to go back.")
            idx = get_valid_int("Choose option: ", 0, len(runs_list))
            if idx == 0:
                break
            
            run = runs_list[idx - 1]
            print("\n" + "=" * 50)
            print(f"Name:       {run.get('name', 'Untitled')}")
            print(f"Category:   {run.get('category', 'General')}")
            print(f"Timestamp:  {run.get('timestamp', 'N/A')}")
            print(f"Rating:     {run.get('rating', 'Unrated')}/5")
            print(f"Tokens:     {run.get('tokens', 'N/A')}")
            params = run.get("parameters", {})
            print(f"Parameters: Temp={params.get('temperature', 'N/A')}, MaxTokens={params.get('max_tokens', 'N/A')}")
            print("-" * 50)
            print("Prompt:")
            print(run.get("prompt"))
            print("-" * 50)
            print("Response:")
            print(run.get("response"))
            
            if "comparison_details" in run:
                print("-" * 50)
                print("Comparison Details:")
                for vi, var in enumerate(run["comparison_details"]["variations"], start=1):
                    print(f"  Variation #{vi}:")
                    print(f"    Template: {var.get('template')}")
                    print(f"    Rating:   {var.get('rating')}/5")
                    print(f"    Tokens:   {var.get('tokens')}")
            print("=" * 50)
            
            input("\nPress Enter to return to saved runs list...")


def main():
    playground = Playground()
    playground.run()


if __name__ == "__main__":
    main()
