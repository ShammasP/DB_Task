# Document Q&A System

An agentic document question-answering system built with LangChain/LangGraph, Weaviate, and Ollama.

## Features

- **Multi-format Document Ingestion**: Text (PDF, DOCX, TXT), Tables (CSV, XLSX), Images (PNG, JPG)
- **Vision Model Support**: Uses LLaVA for image text extraction
- **Hybrid Search**: Combines vector similarity with keyword matching
- **Document Reranking**: Filters and prioritizes relevant documents
- **Query Decomposition**: Breaks complex queries into sub-questions
- **Local LLM**: Runs entirely locally using Ollama (qwen2.5:7b)
- **Web UI**: Interactive chat interface for document Q&A
- **Evaluation Pipeline**: Custom metrics for retrieval and answer quality
- **Containerized**: Full Docker support

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Document Q&A System                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐   │
│  │   FastAPI    │    │   LangGraph  │    │      Query               │   │
│  │   + Web UI   │───▶│    Agent     │───▶│   Decomposition          │   │
│  │              │    │   (RAG)      │    │   + Reranking            │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────┘   │
│         │                   │                        │                   │
│         ▼                   ▼                        ▼                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐   │
│  │  Document    │    │   Weaviate   │    │        Ollama            │   │
│  │  Ingestion   │───▶│   Vector     │◀───│  qwen2.5:7b + llava:7b   │   │
│  │  (Row-based) │    │    Store     │    │  + nomic-embed-text      │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────┘   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Docker and Docker Compose
- ~12GB disk space for models

### Running with Docker

```bash
# Clone and start
git clone <repository-url>
cd DB_Task
docker-compose up -d

# Wait for models to download (first run, ~5-10 min)
docker-compose logs -f ollama-setup

# Access the app
# Web UI: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Verify Installation

```bash
# Check health
curl http://localhost:8000/health

# Ingest sample data
curl -X POST http://localhost:8000/ingest/path \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/app/data/sample"}'

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the price of the Wireless Mouse?"}'
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | System health check |
| `/ingest/upload` | POST | Upload and ingest a file |
| `/ingest/path` | POST | Ingest from file/directory path |
| `/query` | POST | Ask a question |
| `/search` | POST | Search documents |
| `/clear` | POST | Clear all documents |
| `/evaluate/custom` | POST | Run evaluation metrics |

## Usage Examples

### Query Documents

```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={"question": "Who founded TechFlow Solutions?"}
)
print(response.json()["answer"])
# Output: Sarah Chen and Marcus Rodriguez founded TechFlow Solutions in 2018.
```

### Search with Hybrid Mode

```python
response = requests.post(
    "http://localhost:8000/search",
    json={"query": "wireless mouse price", "use_hybrid": True, "k": 5}
)
```

### Run Evaluation

```python
response = requests.post(
    "http://localhost:8000/evaluate/custom?num_samples=15"
)
print(response.json())
```

## Project Structure

```
DB_Task/
├── app/
│   ├── agent.py              # LangGraph RAG agent
│   ├── api.py                # FastAPI server
│   ├── config.py             # Configuration
│   ├── evaluation.py         # Evaluation metrics
│   ├── ingestion.py          # Document processing
│   ├── models.py             # Pydantic models
│   ├── query_decomposition.py # Query breakdown
│   ├── reranker.py           # Document reranking
│   ├── vector_store.py       # Weaviate integration
│   └── static/index.html     # Web UI
├── data/sample/              # Sample test data
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── ARCHITECTURE_REPORT.md
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | qwen2.5:7b | LLM for generation |
| `OLLAMA_EMBED_MODEL` | nomic-embed-text | Embedding model |
| `CHUNK_SIZE_TEXT` | 600 | Text document chunk size |
| `CHUNK_SIZE_TABLE` | 300 | Table chunk size |
| `TOP_K_RESULTS` | 5 | Initial retrieval count |
| `RERANK_TOP_K` | 3 | Final docs after reranking |
| `USE_RERANKER` | true | Enable document reranking |

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Retrieval Accuracy** | % of relevant docs retrieved |
| **Retrieval Precision** | % of retrieved docs that are relevant |
| **Contextual Accuracy** | Whether answer is grounded in context |
| **Contextual Precision** | Relevance of retrieved context |
| **Answer Relevancy** | How well answer addresses question |
| **Faithfulness** | Answer uses only context information |

### Performance Results

| Metric | Score |
|--------|-------|
| Retrieval Accuracy | 90.0% |
| Retrieval Precision | 85.8% |
| Contextual Accuracy | 50.0% |
| Contextual Precision | 32.5% |
| Answer Relevancy | 51.0% |
| Faithfulness | 50.0% |

## Models Used

| Model | Purpose | Size |
|-------|---------|------|
| qwen2.5:7b | Text generation | 4.7 GB |
| nomic-embed-text | Document embeddings | 274 MB |
| llava:7b | Image text extraction | 4.7 GB |

## License

MIT License
