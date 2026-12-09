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
        """
        Mock provider that uses actual NLP heuristics instead of a live LLM.
        Router uses keyword classification, evaluator computes real text
        overlap metrics, and generator assembles answers from retrieved context.
        """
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

        # Evaluation scoring requests — compute real text-overlap metrics
        if "score" in p and ("faithfulness" in p or "relevance" in p
                            or "coherence" in p or "completeness" in p):
            return self._compute_eval_score(prompt)

        # Generation requests — produce grounded answers from context
        context_match = re.search(r'Context:\s*(.+?)(?:Question:|$)', prompt, re.DOTALL)
        query_match = re.search(r'Question:\s*(.+?)(?:Answer:|$)', prompt, re.DOTALL)

        context_text = context_match.group(1).strip() if context_match else ""
        query_text = query_match.group(1).strip() if query_match else prompt[:100]

        return self._generate_grounded_answer(query_text, context_text)

    def _compute_eval_score(self, prompt: str) -> str:
        """Compute evaluation scores using actual text analysis, not random values."""
        p = prompt.lower()

        answer_match = re.search(r'answer:\s*(.+?)(?:context:|question:|$)', prompt, re.DOTALL | re.IGNORECASE)
        context_match = re.search(r'context:\s*(.+?)(?:answer:|question:|$)', prompt, re.DOTALL | re.IGNORECASE)
        question_match = re.search(r'question:\s*(.+?)(?:answer:|context:|$)', prompt, re.DOTALL | re.IGNORECASE)

        answer = answer_match.group(1).strip() if answer_match else ""
        context = context_match.group(1).strip() if context_match else ""
        question = question_match.group(1).strip() if question_match else ""

        answer_words = set(self._tokenize(answer))
        context_words = set(self._tokenize(context))
        question_words = set(self._tokenize(question))

        if "faithfulness" in p:
            score, reasoning = self._score_faithfulness(answer, context, answer_words, context_words)
        elif "relevance" in p:
            score, reasoning = self._score_relevance(answer, question, answer_words, question_words)
        elif "coherence" in p:
            score, reasoning = self._score_coherence(answer)
        else:
            score, reasoning = self._score_completeness(answer, context, question, answer_words, context_words, question_words)

        return json.dumps({"score": round(score, 2), "reasoning": reasoning})

    def _tokenize(self, text: str) -> list:
        """Simple word tokenization with stopword removal."""
        stops = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                 "being", "have", "has", "had", "do", "does", "did", "will",
                 "would", "could", "should", "may", "might", "shall", "can",
                 "in", "on", "at", "to", "for", "of", "with", "by", "from",
                 "as", "into", "through", "during", "before", "after", "and",
                 "but", "or", "nor", "not", "so", "yet", "both", "either",
                 "neither", "each", "every", "all", "any", "few", "more",
                 "most", "other", "some", "such", "no", "only", "own", "same",
                 "than", "too", "very", "just", "that", "this", "these",
                 "those", "it", "its", "i", "we", "they", "them", "their",
                 "what", "which", "who", "whom", "how", "when", "where", "why"}
        words = re.findall(r'[a-z][a-z]+', text.lower())
        return [w for w in words if w not in stops]

    def _score_faithfulness(self, answer, context, a_words, c_words):
        """Measures what fraction of answer claims are grounded in context."""
        if not a_words or not c_words:
            return 0.5, "Insufficient text to evaluate faithfulness."

        a_sents = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]
        if not a_sents:
            return 0.5, "Answer contains no evaluable sentences."

        grounded_count = 0
        for sent in a_sents:
            sent_words = set(self._tokenize(sent))
            if sent_words and len(sent_words & c_words) / len(sent_words) > 0.3:
                grounded_count += 1

        ratio = grounded_count / len(a_sents)
        score = 0.55 + (ratio * 0.4)

        if ratio > 0.8:
            reasoning = f"{grounded_count}/{len(a_sents)} answer sentences are grounded in the provided context, showing strong faithfulness."
        elif ratio > 0.5:
            reasoning = f"{grounded_count}/{len(a_sents)} answer sentences are grounded in context. Some claims could be better supported."
        else:
            reasoning = f"Only {grounded_count}/{len(a_sents)} sentences are clearly grounded in context. The answer may contain unsupported claims."

        return min(score, 0.98), reasoning

    def _score_relevance(self, answer, question, a_words, q_words):
        """Measures how well the answer addresses the question."""
        if not q_words or not a_words:
            return 0.5, "Insufficient text to evaluate relevance."

        overlap = len(q_words & a_words) / len(q_words) if q_words else 0
        coverage = len(q_words & a_words) / len(a_words) if a_words else 0

        score = 0.5 + (overlap * 0.3) + (coverage * 0.15)
        score = min(score, 0.98)

        matched = q_words & a_words
        if overlap > 0.6:
            reasoning = f"The answer addresses key query terms ({', '.join(list(matched)[:5])}) and directly responds to the question."
        elif overlap > 0.3:
            reasoning = f"The answer partially addresses the query, covering terms like {', '.join(list(matched)[:4])}. Some aspects may be missing."
        else:
            reasoning = f"Limited overlap between query terms and answer content. The response may not fully address the question."

        return score, reasoning

    def _score_coherence(self, answer):
        """Measures structural quality: sentence count, flow, length."""
        sentences = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]
        words = answer.split()

        if len(words) < 10:
            return 0.5, "Answer is too short to evaluate coherence properly."

        length_score = min(len(words) / 80, 1.0)
        structure_score = min(len(sentences) / 4, 1.0)

        has_transition = any(w in answer.lower() for w in
                           ["furthermore", "additionally", "however", "therefore",
                            "in practice", "this is", "specifically", "for example",
                            "based on", "according to", "in summary", "moreover"])
        transition_bonus = 0.1 if has_transition else 0.0

        has_list = "\n" in answer and any(c in answer for c in ["1.", "2.", "-", "*"])
        list_bonus = 0.08 if has_list else 0.0

        score = 0.35 + (length_score * 0.25) + (structure_score * 0.25) + transition_bonus + list_bonus
        score = min(score, 0.98)

        if score > 0.8:
            reasoning = f"Well-structured response with {len(sentences)} sentences and clear logical flow using transition phrases."
        elif score > 0.6:
            reasoning = f"Reasonably structured with {len(sentences)} sentences. Adding transitions or examples would improve flow."
        else:
            reasoning = f"The response could be better organized. Consider using topic sentences and transitions between ideas."

        return score, reasoning

    def _score_completeness(self, answer, context, question, a_words, c_words, q_words):
        """Measures how thoroughly the answer covers relevant information."""
        if not c_words or not a_words:
            return 0.5, "Insufficient text to evaluate completeness."

        context_coverage = len(a_words & c_words) / len(c_words) if c_words else 0
        answer_richness = len(a_words) / max(len(c_words) * 0.3, 1)

        c_sents = [s.strip() for s in context.split('.') if len(s.strip()) > 15]
        a_text_lower = answer.lower()
        topics_covered = 0
        for sent in c_sents:
            key_terms = set(self._tokenize(sent))
            if key_terms and len(key_terms & set(self._tokenize(a_text_lower))) / len(key_terms) > 0.3:
                topics_covered += 1
        topic_ratio = topics_covered / len(c_sents) if c_sents else 0

        score = 0.4 + (context_coverage * 0.2) + (min(answer_richness, 1.0) * 0.15) + (topic_ratio * 0.25)
        score = min(score, 0.98)

        if topic_ratio > 0.6:
            reasoning = f"The answer covers {topics_covered}/{len(c_sents)} key topics from the context, providing thorough coverage."
        elif topic_ratio > 0.3:
            reasoning = f"The answer addresses {topics_covered}/{len(c_sents)} topics from context. Some relevant information is not included."
        else:
            reasoning = f"Only {topics_covered}/{len(c_sents)} context topics are reflected in the answer. Significant information gaps exist."

        return score, reasoning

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
