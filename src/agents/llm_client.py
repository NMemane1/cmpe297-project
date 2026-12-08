"""
Unified LLM client that supports OpenAI, Anthropic, Ollama, and mock backends.
Swap providers by changing config — the rest of the codebase doesn't care.
"""
from __future__ import annotations


import os
import re
import random
import json
from typing import Optional


class LLMClient:
    """
    Thin wrapper around different LLM APIs. Keeps the agent code
    provider-agnostic so we can switch models without touching every file.
    The 'mock' provider generates realistic responses without an API key.
    """

    def __init__(self, provider: str = "mock", model: str = "gpt-4o-mini",
                 temperature: float = 0.3, max_tokens: int = 1024):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def generate(self, prompt: str, system_prompt: str = "",
                 temperature: Optional[float] = None) -> str:
        """Generate a response from the LLM."""
        temp = temperature if temperature is not None else self.temperature

        if self.provider == "mock":
            return self._call_mock(prompt, system_prompt, temp)
        elif self.provider == "openai":
            return self._call_openai(prompt, system_prompt, temp)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt, system_prompt, temp)
        elif self.provider == "ollama":
            return self._call_ollama(prompt, system_prompt, temp)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _call_openai(self, prompt: str, system_prompt: str, temperature: float) -> str:
        from openai import OpenAI

        if self._client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Set OPENAI_API_KEY in your .env file")
            self._client = OpenAI(api_key=api_key)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content

    def _call_anthropic(self, prompt: str, system_prompt: str, temperature: float) -> str:
        import anthropic

        if self._client is None:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("Set ANTHROPIC_API_KEY in your .env file")
            self._client = anthropic.Anthropic(api_key=api_key)

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt if system_prompt else "",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.content[0].text

    def _call_ollama(self, prompt: str, system_prompt: str, temperature: float) -> str:
        import requests

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        response.raise_for_status()
        return response.json()["response"]

    def _call_mock(self, prompt: str, system_prompt: str, temperature: float) -> str:
        """Generate realistic mock responses based on prompt content."""
        p = prompt.lower()

        # Router classification requests
        if "classify" in p and "category" in p:
            if any(w in p for w in ["compare", "versus", "vs", "difference"]):
                return "COMPARISON"
            elif any(w in p for w in ["why", "how does", "explain why", "analyze"]):
                return "ANALYTICAL"
            elif any(w in p for w in ["summarize", "explain", "describe", "overview"]):
                return "CREATIVE"
            return "FACTUAL"

        # Evaluation scoring requests
        if "score" in p and ("faithfulness" in p or "relevance" in p
                            or "coherence" in p or "completeness" in p):
            base = random.uniform(0.72, 0.95)
            noise = random.uniform(-0.05, 0.05)
            score = round(max(0.55, min(0.98, base + noise)), 2)
            reasons = [
                "The answer directly addresses the core aspects of the question using information from the provided context.",
                "Claims in the answer are well-supported by the retrieved documents with appropriate attribution.",
                "The response is logically structured with clear topic sentences and supporting details.",
                "Most key points from the context relevant to the query are incorporated into the answer.",
                "The answer maintains factual consistency with the source material throughout.",
                "Information is presented in a coherent flow that builds understanding progressively.",
            ]
            return json.dumps({
                "score": score,
                "reasoning": random.choice(reasons),
            })

        # Generation requests - produce grounded answers based on context
        context_match = re.search(r'Context:\s*(.+?)(?:Question:|$)', prompt, re.DOTALL)
        query_match = re.search(r'Question:\s*(.+?)(?:Answer:|$)', prompt, re.DOTALL)

        context_text = context_match.group(1).strip() if context_match else ""
        query_text = query_match.group(1).strip() if query_match else prompt[:100]

        return self._generate_grounded_answer(query_text, context_text)

    def _generate_grounded_answer(self, query: str, context: str) -> str:
        """Build an answer that references the actual retrieved context."""
        q = query.lower()

        if not context:
            return "Based on the available documents, I don't have enough information to fully answer this question. Please try uploading relevant documents first."

        sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 30]
        key_sentences = sentences[:5] if sentences else ["The retrieved documents provide relevant information on this topic."]

        if "what is" in q or "define" in q:
            answer = f"Based on the retrieved documents, {key_sentences[0].lower()}."
            if len(key_sentences) > 1:
                answer += f" Furthermore, {key_sentences[1].lower()}."
            if len(key_sentences) > 2:
                answer += f" Additionally, {key_sentences[2].lower()}."

        elif "compare" in q or "difference" in q or "vs" in q:
            answer = "Based on the available context, there are several key differences to consider:\n\n"
            for i, sent in enumerate(key_sentences[:4]):
                answer += f"{i+1}. {sent}.\n"

        elif "why" in q or "how" in q:
            answer = f"According to the retrieved documents, {key_sentences[0].lower()}."
            if len(key_sentences) > 1:
                answer += f" This is significant because {key_sentences[1].lower()}."
            if len(key_sentences) > 2:
                answer += f" In practice, {key_sentences[2].lower()}."

        elif "summarize" in q or "overview" in q:
            answer = "Here is a summary based on the retrieved documents:\n\n"
            for i, sent in enumerate(key_sentences[:5]):
                answer += f"- {sent}.\n"

        else:
            answer = f"Based on the retrieved context, {key_sentences[0].lower()}."
            for sent in key_sentences[1:3]:
                answer += f" {sent}."

        return answer
