"""
Unified LLM client that supports OpenAI, Anthropic, and Ollama backends.
Swap providers by changing config — the rest of the codebase doesn't care.
"""
from __future__ import annotations


import os
from typing import Optional


class LLMClient:
    """
    Thin wrapper around different LLM APIs. Keeps the agent code
    provider-agnostic so we can switch models without touching every file.
    """

    def __init__(self, provider: str = "openai", model: str = "gpt-4o-mini",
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

        if self.provider == "openai":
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
