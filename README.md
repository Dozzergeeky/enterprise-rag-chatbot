# Enterprise Document Intelligence Chatbot

An end-to-end Data Science and GenAI portfolio project that combines NLP,
Retrieval-Augmented Generation, LangChain, quantized embeddings, Qdrant vector
search, Streamlit deployment, and MLOps evaluation concepts.

## Why This Project Fits RMG Reporting

This project maps well to an 11-week Data Science training path because it shows:

- Python application development
- NLP text preprocessing and chunking
- Embeddings and semantic search
- RAG-based question answering
- LangChain document splitting, retrieval, prompting, and model orchestration
- Quantized FastEmbed retrieval stored in a local Qdrant vector database
- Gemini Flash answer generation with source-grounded context
- Markdown-formatted answers rendered directly in Streamlit
- Streamlit deployment
- Retrieval evaluation and MLOps-ready tracking

## Architecture

```mermaid
flowchart LR
    A[PDF/DOCX/TXT Upload] --> B[Document Loader]
    B --> C[Text Cleaning and Chunking]
    C --> D[LangChain Text Splitter]
    D --> E[Quantized FastEmbed Model]
    E --> K[Qdrant Vector Store]
    F[User Question] --> H[LangChain Retriever]
    K --> H
    H --> I[Gemini Flash via LangChain]
    I --> J[Answer with Source Citations]
```

## Tech Stack

- Python
- Streamlit
- LangChain
- Quantized FastEmbed embeddings
- Qdrant local vector store
- Gemini Flash generation model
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
QUANT_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
QUANT_EMBEDDING_CACHE_PATH=artifacts/fastembed_cache
QDRANT_PATH=artifacts/qdrant_db
QDRANT_COLLECTION_NAME=enterprise-documents
```

## LangChain RAG Method

This project follows the LangChain + Qdrant shape from the Star Wars Movie Expert example while keeping Streamlit and Gemini Flash generation:

- Documents are loaded locally, normalized, and split with LangChain text splitters.
- Chunks are embedded with FastEmbed's quantized local model and stored in Qdrant local mode.
- Questions retrieve top-k Qdrant matches through LangChain's Qdrant vector store wrapper.
- Gemini Flash is called through `ChatGoogleGenerativeAI` and constrained to the retrieved source context.
- Gemini answers are requested as GitHub-flavored Markdown and can be downloaded as `.md` files from the app.

Run the app:

```bash
python -m streamlit run app.py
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
Generation, Python, LangChain, quantized FastEmbed embeddings, Qdrant vector
search, Gemini Flash answer generation, and Streamlit to answer user queries
from uploaded documents with source-grounded responses and retrieval evaluation
support.

## Next Enhancements

- Add MLflow logging for retrieval accuracy, latency, chunk size, and top-k.
- Add Dockerfile and cloud deployment.
- Add authentication and private document storage.
- Add answer quality evaluation using a curated Q&A test set.
