from src.enterprise_rag.schema import Document
from src.enterprise_rag.text_splitter import split_documents


def test_split_documents_preserves_source() -> None:
    document = Document(text="First paragraph.\n\nSecond paragraph.", source="sample.txt")

    chunks = split_documents([document], chunk_size=40, chunk_overlap=5)

    assert chunks
    assert chunks[0].source == "sample.txt"
