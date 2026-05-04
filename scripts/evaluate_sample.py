from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.enterprise_rag.evaluation import EvalCase, evaluate_retrieval
from src.enterprise_rag.rag_pipeline import RagPipeline


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    pipeline = RagPipeline()
    pipeline.ingest([Path("sample_documents/hr_policy.txt")])

    cases = [
        EvalCase(
            question="How many annual leave days do full-time employees receive?",
            expected_source="hr_policy.txt",
        ),
        EvalCase(
            question="What are the core remote collaboration hours?",
            expected_source="hr_policy.txt",
        ),
        EvalCase(
            question="Can confidential client documents be uploaded to public tools?",
            expected_source="hr_policy.txt",
        ),
    ]

    results = evaluate_retrieval(pipeline, cases)
    hits = sum(result.hit for result in results)
    hit_rate = hits / len(results)

    print(f"Retrieval hit rate: {hit_rate:.2%}")
    for result in results:
        print(
            f"- hit={result.hit} latency={result.latency_seconds:.3f}s "
            f"question={result.question!r} top_source={result.top_source!r}"
        )

    try:
        import mlflow

        with mlflow.start_run(run_name="sample-retrieval-eval"):
            mlflow.log_metric("hit_rate", hit_rate)
            for index, result in enumerate(results):
                mlflow.log_metric(f"latency_seconds_case_{index}", result.latency_seconds)
        print("Logged evaluation metrics to MLflow.")
    except Exception:
        print("MLflow is not installed or not configured; printed metrics only.")


if __name__ == "__main__":
    main()
