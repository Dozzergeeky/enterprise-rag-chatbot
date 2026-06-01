from __future__ import annotations

import os

from .config import AppConfig, DEFAULT_SYSTEM_PROMPT
from .schema import RetrievalResult


def generate_answer(question: str, contexts: list[RetrievalResult], config: AppConfig) -> str:
    try:
        answer = _langchain_gemini_answer(question, contexts, config)
        return answer or fallback_answer(contexts)
    except Exception as exc:
        grounded = fallback_answer(contexts)
        return (
            f"{grounded}\n\n"
            f"Note: Gemini generation failed with {type(exc).__name__}. "
            "The answer above is an extractive fallback from retrieved context."
        )


def build_context(contexts: list[RetrievalResult]) -> str:
    return "\n\n".join(
        f"[Source {index}: {format_source(result)}]\n{result.chunk.text}"
        for index, result in enumerate(contexts, start=1)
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


def _langchain_gemini_answer(
    question: str,
    contexts: list[RetrievalResult],
    config: AppConfig,
) -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini generation requires GOOGLE_API_KEY or GEMINI_API_KEY in .env.")

    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise RuntimeError(
            "Gemini generation through LangChain requires langchain-google-genai. "
            "Install project dependencies with: pip install -r requirements.txt"
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DEFAULT_SYSTEM_PROMPT),
            (
                "human",
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Write the answer in Markdown. Do not wrap the whole answer in a code block.\n"
                "Answer:",
            ),
        ]
    )
    llm = ChatGoogleGenerativeAI(
        model=config.gemini_generation_model,
        api_key=api_key,
        temperature=0.1,
        max_output_tokens=config.max_new_tokens,
    )
    chain = prompt | llm | StrOutputParser()
    return str(chain.invoke({"context": build_context(contexts), "question": question}))
