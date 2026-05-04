from __future__ import annotations

from dataclasses import dataclass
import time

from .rag_pipeline import RagPipeline


@dataclass
class EvalCase:
    question: str
    expected_source: str


@dataclass
class EvalResult:
    question: str
    expected_source: str
    top_source: str | None
    hit: bool
    latency_seconds: float


def evaluate_retrieval(pipeline: RagPipeline, cases: list[EvalCase]) -> list[EvalResult]:
    results: list[EvalResult] = []
    for case in cases:
        start = time.perf_counter()
        answer = pipeline.ask(case.question)
        latency = time.perf_counter() - start
        top_source = answer.sources[0].chunk.source if answer.sources else None
        results.append(
            EvalResult(
                question=case.question,
                expected_source=case.expected_source,
                top_source=top_source,
                hit=top_source == case.expected_source,
                latency_seconds=latency,
            )
        )
    return results
