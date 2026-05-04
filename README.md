# Enterprise Document Intelligence Chatbot

An end-to-end Data Science and GenAI portfolio project that combines NLP,
Retrieval-Augmented Generation, Gemini Embedding 2, LangChain-style architecture,
vector search, Streamlit deployment, and MLOps evaluation concepts.

## Why This Project Fits RMG Reporting

This project maps well to an 11-week Data Science training path because it shows:

- Python application development
- NLP text preprocessing and chunking
- Embeddings and semantic search
- RAG-based question answering
- Gemini Embedding 2 retrieval with task-specific query/document prefixes
- Gemini answer generation with source-grounded context
- Markdown-formatted answers rendered directly in Streamlit
- Streamlit deployment
- Retrieval evaluation and MLOps-ready tracking

## Architecture

```mermaid
flowchart LR
    A[PDF/DOCX/TXT Upload] --> B[Document Loader]
    B --> C[Text Cleaning and Chunking]
    C --> D[Embedding Model]
    D --> E[Gemini Embedding 2]
    E --> K[Vector Store]
    F[User Question] --> G[Query Prefix]
    G --> E
    K --> H[Top-K Context Retrieval]
    H --> I[Gemini Generator]
    I --> J[Answer with Source Citations]
```

## Tech Stack

- Python
- Streamlit
- Gemini Embedding 2
- Gemini generation model
- Local JSON vector store in v1
- Optional MLflow for experiment tracking

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set these Gemini values in `.env`:

```bash
GEMINI_API_KEY=your_google_api_key_here
GEMINI_GENERATION_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_OUTPUT_DIMENSIONALITY=768
```

## Gemini RAG Method

This project follows the Google Developers Blog approach for Gemini Embedding 2:

- Query embeddings use a task prefix: `task: question answering | query: ...`
- Document embeddings use: `title: ... | text: ...`
- Gemini embeddings are stored at 768 dimensions for efficient vector search.
- Each chunk is embedded separately so the vector store can retrieve precise source passages.
- Embeddings are cached locally under `artifacts/` so rebuilding an index does not repeat completed Gemini API calls.
- The default chunk size is larger than a basic demo chunk to reduce free-tier embedding quota pressure.
- Gemini answers are requested as GitHub-flavored Markdown and can be downloaded as `.md` files from the app.
- The architecture can be extended to multimodal RAG because Gemini Embedding 2 supports text, images, video, audio, and documents in a shared embedding space.

Run the app:

```bash
streamlit run app.py
```

Run a quick sample query:

```bash
python scripts/run_sample_query.py
```

Run retrieval evaluation:

```bash
python scripts/evaluate_sample.py
```

Run with Docker:

```bash
docker build -t enterprise-rag .
docker run -p 8501:8501 --env-file .env enterprise-rag
```

## Resume Bullet

Built an enterprise document intelligence chatbot using Retrieval-Augmented
Generation, Python, Gemini Embedding 2, task-specific semantic retrieval, vector
search, Gemini answer generation, and Streamlit to answer user queries from
uploaded documents with source-grounded responses and retrieval evaluation
support.

## Next Enhancements

- Replace the local JSON vector store with FAISS or ChromaDB.
- Add MLflow logging for retrieval accuracy, latency, chunk size, and top-k.
- Add Dockerfile and cloud deployment.
- Add authentication and private document storage.
- Add answer quality evaluation using a curated Q&A test set.
