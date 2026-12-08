"""
Generator Agent: produces answers grounded in retrieved context.
Adapts its style based on the query category from the router.
"""
from __future__ import annotations



GENERATOR_PROMPT = """You are a knowledgeable assistant. Answer the user's question using ONLY the context provided below. Be thorough but concise.

Rules:
1. Base your answer strictly on the provided context
2. If the context doesn't contain enough information, say "Based on the available documents, I don't have enough information to fully answer this."
3. Reference specific parts of the context when relevant
4. For comparisons, present both sides fairly
5. Keep technical accuracy as the top priority

Context:
{context}

Question: {query}

Answer:"""

CATEGORY_INSTRUCTIONS = {
    "FACTUAL": "Provide a direct, precise answer. Lead with the key fact.",
    "ANALYTICAL": "Break down the analysis step by step. Consider multiple angles from the sources.",
    "CREATIVE": "Provide a clear, well-structured summary. Use analogies if helpful.",
    "COMPARISON": "Create a structured comparison. Use a point-by-point format when possible.",
}


class GeneratorAgent:
    """
    Generates grounded responses using retrieved context.
    Tailors the response style to the query category.
    """

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def generate(self, query: str, context: str, category: str = "FACTUAL",
                 sources: list = None) -> dict:
        """
        Generate an answer for the query using the given context.
        Returns the answer text along with metadata about the generation.
        """
        if not context:
            return {
                "answer": "I don't have any relevant documents to answer this question. Please try uploading some documents first.",
                "category": category,
                "grounded": False,
                "sources_used": 0,
            }

        style_instruction = CATEGORY_INSTRUCTIONS.get(category, "")
        prompt = GENERATOR_PROMPT.format(context=context, query=query)
        if style_instruction:
            prompt = f"{style_instruction}\n\n{prompt}"

        system_prompt = (
            "You are a helpful document Q&A assistant. Your answers must be "
            "grounded in the provided context. Never make up information."
        )

        answer = self.llm_client.generate(prompt, system_prompt=system_prompt)

        source_refs = []
        if sources:
            for s in sources:
                source_refs.append(
                    f"[{s['index']}] {s['filename']} (relevance: {s['score']:.2f})"
                )

        return {
            "answer": answer,
            "category": category,
            "grounded": True,
            "sources_used": len(sources) if sources else 0,
            "source_references": source_refs,
        }
