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


def main():
    builder = RAGPromptBuilder()

    builder.add_context(
        [
            "Python is a high-level programming language created by Guido van Rossum.",
            "Python was first released in 1991.",
        ]
    )
    builder.set_question("Who created Python and when was it released?")
    builder.set_format("bullet points")
    builder.enable_citations(True)

    prompt = builder.build()
    print("Generated Prompt:")
    print(prompt)


if __name__ == "__main__":
    main()
