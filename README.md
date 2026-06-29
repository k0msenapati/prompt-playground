# Prompt Engineering Playground

A command-line Python playground and set of task scripts to explore prompt engineering techniques (Basic Prompt Tester, Role-Based Prompts, Few-Shot Learning, Chain-of-Thought, RAG, and Comparison) using the Groq API.


## Features

- **Interactive Playground (`prompt_playground.py`)**:
  - **Basic Prompt Tester**: Run prompts with custom parameters (temperature, max tokens) and rate responses.
  - **Role-Based Prompts**: Test input with predefined (e.g., Coding Tutor, Business Analyst) or custom AI roles.
  - **Few-Shot Learning**: Compare model outputs with and without interactively defined examples.
  - **Chain-of-Thought**: Extract reasoning steps and compare side-by-side with direct solutions.
  - **RAG Prompt Builder**: Assemble context documents and configure formatting and citation rules.
  - **Prompt Comparison**: Test multiple variations of prompt templates against the same input side-by-side.
  - **Save/Load Prompts**: Persist, search, filter, import, and export your successful prompt runs and ratings.
- **Task Scripts**:
  - `task1_prompt_improvements.py`: Explore basic prompt improvement techniques.
  - `task2_role_prompts.py`: Work with role-based prompt templates.
  - `task3_fewshot_templates.py`: Use few-shot example sets to guide outputs.
  - `task4_cot_solver.py`: Solve complex logic or debugging tasks using Chain-of-Thought.
  - `task5_rag_prompt_builder.py`: Programmatically build custom context-aware prompts.


## Installation & Setup

1. **Clone the repository** and navigate to the project directory:
   ```bash
   git clone https://github.com/k0msenapati/prompt-playground.git
   cd prompt-playground
   ```

2. **Configure Environment Variables**:
   Create a `.env` file from the example:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Install and Use `uv`**:
   This project uses [uv](https://github.com/astral-sh/uv) for Python project and package management.

   If you don't have `uv` installed, you can install it using:
   ```bash
   # On macOS/Linux:
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   
   All dependencies and environments will be managed automatically when running scripts with `uv run`.


## Usage

### 1. Run the Prompt Engineering Playground CLI
Start the main playground menu using `uv run`:
```bash
uv run prompt_playground.py
```

### 2. Run Individual Task Scripts
Run any task script:
```bash
uv run task1_prompt_improvements.py
uv run task2_role_prompts.py
uv run task3_fewshot_templates.py
uv run task4_cot_solver.py
uv run task5_rag_prompt_builder.py
```


## Assignment Information

### Source
These exercises are from Day 3 of the [RAG-ZERO-HERO-10DAYS](https://github.com/k0msenapati/RAG-ZERO-HERO-10DAYS/) repository.

