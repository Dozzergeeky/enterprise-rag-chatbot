from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.enterprise_rag.rag_pipeline import RagPipeline


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    sample_path = Path("sample_documents/hr_policy.txt")
    pipeline = RagPipeline()
    chunks = pipeline.ingest([sample_path])
    print(f"Indexed chunks: {chunks}")

    answer = pipeline.ask("How many days of annual leave are available?")
    print("\nQuestion:", answer.question)
    print("\nAnswer:\n", answer.answer)
    print("\nSources:")
    for source in answer.sources:
        print(f"- {source.chunk.source} score={source.score:.3f}")


if __name__ == "__main__":
    main()
