from __future__ import annotations

import os

from .config import AppConfig, DEFAULT_SYSTEM_PROMPT
from .schema import RetrievalResult


def generate_answer(question: str, contexts: list[RetrievalResult], config: AppConfig) -> str:
    prompt = build_prompt(question, contexts)
    try:
        answer = _gemini_answer(prompt, config)
        return answer or fallback_answer(contexts)
    except Exception as exc:
        grounded = fallback_answer(contexts)
        return (
            f"{grounded}\n\n"
            f"Note: Gemini generation failed with {type(exc).__name__}. "
            "The answer above is an extractive fallback from retrieved context."
        )


def build_prompt(question: str, contexts: list[RetrievalResult]) -> str:
    context_text = "\n\n".join(
        f"[Source {index}: {format_source(result)}]\n{result.chunk.text}"
        for index, result in enumerate(contexts, start=1)
    )
    return (
        f"{DEFAULT_SYSTEM_PROMPT}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Write the answer in Markdown. Do not wrap the whole answer in a code block.\n"
        "Answer:"
    )


def fallback_answer(contexts: list[RetrievalResult]) -> str:
    if not contexts or contexts[0].score <= 0:
        return "The uploaded documents do not provide enough information to answer this question."

    best = contexts[0]
    trimmed = best.chunk.text.strip().replace("\n", " ")
    if len(trimmed) > 900:
        trimmed = trimmed[:900].rsplit(" ", 1)[0] + "..."
    return (
        "### Grounded answer\n\n"
        f"{trimmed}\n\n"
        f"**Primary source:** {format_source(best)}"
    )


def format_source(result: RetrievalResult) -> str:
    page = f", page {result.chunk.page}" if result.chunk.page else ""
    return f"{result.chunk.source}{page}, score {result.score:.3f}"


def _gemini_answer(prompt: str, config: AppConfig) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini generation requires GEMINI_API_KEY or GOOGLE_API_KEY in .env.")

    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=config.gemini_generation_model,
        contents=prompt,
        config={
            "temperature": 0.1,
            "max_output_tokens": config.max_new_tokens,
        },
    )
    return response.text or ""
