# Document Q&A System - Architecture Report

## Table of Contents
1. [Executive Summary](#executive-summary)
2. [System Architecture](#system-architecture)
3. [Data Flow](#data-flow)
4. [Component Details](#component-details)
5. [Optimizations](#optimizations)
6. [Evaluation Results](#evaluation-results)
7. [Task Completion Summary](#task-completion-summary)

---

## Executive Summary

This document describes the architecture of an **Agentic Document Question-Answering System** that enables users to ingest various document types and query them using natural language.

### Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Agent Framework | LangGraph/LangChain | RAG pipeline orchestration |
| Vector Database | Weaviate | Document embedding storage |
| LLM | Ollama (qwen2.5:7b) | Text generation |
| Embeddings | nomic-embed-text | Document/query embeddings |
| Vision | llava:7b | Image text extraction |
| API | FastAPI | REST endpoints |
| Containerization | Docker Compose | Deployment |

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                                  CLIENT LAYER                                    │
│                    ┌─────────────────────────────────────┐                      │
│                    │         Web UI / API Client         │                      │
│                    └─────────────────┬───────────────────┘                      │
│                                      │                                           │
├──────────────────────────────────────┼──────────────────────────────────────────┤
│                                  API LAYER                                       │
│                    ┌─────────────────▼───────────────────┐                      │
│                    │     FastAPI Server (Port 8000)      │                      │
│                    │  /query  /ingest  /search  /evaluate│                      │
│                    └─────────────────┬───────────────────┘                      │
│                                      │                                           │
├──────────────────────────────────────┼──────────────────────────────────────────┤
│                              APPLICATION LAYER                                   │
│                                      │                                           │
│  ┌───────────────────────────────────▼───────────────────────────────────────┐  │
│  │                         LangGraph Agent                                    │  │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                 │  │
│  │  │   Analyze    │───▶│   Retrieve   │───▶│   Rerank     │                 │  │
│  │  │    Query     │    │  (Hybrid)    │    │  Documents   │                 │  │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘                 │  │
│  │         │                                       │                          │  │
│  │         ▼                                       ▼                          │  │
│  │  ┌──────────────┐                       ┌──────────────┐                  │  │
│  │  │  Decompose   │                       │   Generate   │──▶ Answer        │  │
│  │  │  (Complex)   │                       │    Answer    │                  │  │
│  │  └──────────────┘                       └──────────────┘                  │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│                                                                                  │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │                      Document Ingestion Pipeline                           │  │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                    │  │
│  │  │    Text     │    │   Tables    │    │   Images    │                    │  │
│  │  │  Chunking   │    │ Row-by-Row  │    │   LLaVA     │                    │  │
│  │  │  (600 chr)  │    │  (precise)  │    │ Extraction  │                    │  │
│  │  └─────────────┘    └─────────────┘    └─────────────┘                    │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│                                                                                  │
├──────────────────────────────────────────────────────────────────────────────────┤
│                               STORAGE LAYER                                      │
│                                                                                  │
│  ┌──────────────────────────────────┐    ┌──────────────────────────────────┐   │
│  │      Weaviate (Port 8080)        │    │       Ollama (Port 11434)        │   │
│  │  ┌────────────────────────────┐  │    │  ┌────────────────────────────┐  │   │
│  │  │    Vector Store            │  │    │  │    qwen2.5:7b              │  │   │
│  │  │  • Document embeddings     │  │    │  │  • Text generation         │  │   │
│  │  │  • Hybrid search (BM25+vec)│  │    │  │  • Query analysis          │  │   │
│  │  │  • Metadata filtering      │  │    │  ├────────────────────────────┤  │   │
│  │  └────────────────────────────┘  │    │  │    llava:7b                │  │   │
│  └──────────────────────────────────┘    │  │  • Image understanding     │  │   │
│                                          │  ├────────────────────────────┤  │   │
│                                          │  │    nomic-embed-text        │  │   │
│                                          │  │  • Document embeddings     │  │   │
│                                          │  └────────────────────────────┘  │   │
│                                          └──────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Docker Container Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              Docker Network: docqa-network                       │
│                                                                                  │
│  ┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────┐  │
│  │   docqa-weaviate    │  │    docqa-ollama     │  │      docqa-app          │  │
│  │   Port: 8080        │  │   Port: 11434       │  │   Port: 8000            │  │
│  │   Weaviate DB       │  │   qwen2.5:7b        │  │   FastAPI + LangGraph   │  │
│  │                     │  │   llava:7b          │  │   + Web UI              │  │
│  │   Volume:           │  │   nomic-embed-text  │  │                         │  │
│  │   weaviate_data     │  │   Volume:           │  │   Volumes:              │  │
│  │                     │  │   ollama_data       │  │   ./data                │  │
│  └─────────────────────┘  └─────────────────────┘  └─────────────────────────┘  │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### Document Ingestion Flow

```
┌──────────────┐     ┌───────────────┐     ┌────────────────┐
│   Document   │────▶│   File Type   │────▶│    Process     │
│   Upload     │     │   Detection   │     │    by Type     │
└──────────────┘     └───────────────┘     └────────┬───────┘
                                                    │
                     ┌──────────────────────────────┼──────────────────────────────┐
                     ▼                              ▼                              ▼
              ┌─────────────┐               ┌─────────────┐               ┌─────────────┐
              │    Text     │               │   Tables    │               │   Images    │
              │  Chunking   │               │ Row-by-Row  │               │   LLaVA     │
              │  (600 chr)  │               │  Documents  │               │ Extraction  │
              └──────┬──────┘               └──────┬──────┘               └──────┬──────┘
                     │                             │                             │
                     └─────────────────────────────┼─────────────────────────────┘
                                                   ▼
                                          ┌───────────────┐
                                          │   Embedding   │
                                          │  Generation   │
                                          └───────┬───────┘
                                                  ▼
                                          ┌───────────────┐
                                          │   Weaviate    │
                                          │   Storage     │
                                          └───────────────┘
```

### Query Processing Flow

```
┌──────────────┐     ┌───────────────┐     ┌────────────────┐
│    User      │────▶│   Complexity  │────▶│    Route       │
│   Question   │     │   Analysis    │     │   Decision     │
└──────────────┘     └───────────────┘     └────────┬───────┘
                                                    │
                            ┌───────────────────────┴───────────────────────┐
                            ▼                                               ▼
                     ┌─────────────┐                                 ┌─────────────┐
                     │   Simple    │                                 │   Complex   │
                     │   Query     │                                 │   Query     │
                     └──────┬──────┘                                 └──────┬──────┘
                            │                                               │
                            ▼                                               ▼
                     ┌─────────────┐                                 ┌─────────────┐
                     │   Hybrid    │                                 │  Decompose  │
                     │   Search    │                                 │  to Sub-Qs  │
                     └──────┬──────┘                                 └──────┬──────┘
                            │                                               │
                            │                                               ▼
                            │                                        ┌─────────────┐
                            │                                        │  Parallel   │
                            │                                        │  Retrieval  │
                            │                                        └──────┬──────┘
                            │                                               │
                            └───────────────────────┬───────────────────────┘
                                                    ▼
                                            ┌─────────────┐
                                            │   Rerank    │
                                            │  Documents  │
                                            └──────┬──────┘
                                                   ▼
                                            ┌─────────────┐
                                            │  Generate   │
                                            │   Answer    │
                                            └──────┬──────┘
                                                   ▼
                                            ┌─────────────┐
                                            │  Response   │
                                            └─────────────┘
```

---

## Component Details

### 1. Document Ingestion (`app/ingestion.py`)

**Supported Formats:**

| Type | Extensions | Processing Strategy |
|------|------------|---------------------|
| Text | .pdf, .docx, .txt, .md | Chunk at 600 chars with 100 overlap |
| Table | .csv, .xlsx | **Row-by-row documents** for precise retrieval |
| Image | .png, .jpg, .jpeg | LLaVA vision model text extraction |

**Key Optimization:** Tables are converted to individual row documents rather than chunked text, enabling precise product/record retrieval.

### 2. Vector Store (`app/vector_store.py`)

**Search Methods:**

| Method | Description | Use Case |
|--------|-------------|----------|
| Similarity Search | Pure vector nearest-neighbor | Semantic queries |
| **Hybrid Search** | Vector + BM25 keyword matching | Product names, exact terms |

**Key Optimization:** Hybrid search (alpha=0.5) dramatically improves retrieval for structured data like product names.

### 3. LangGraph Agent (`app/agent.py`)

**State Machine:**
```
analyze_query ─┬─ simple ──── hybrid_retrieve ──┬── rerank ── generate_answer ── END
               │                                │
               └─ complex ── decompose ─────────┘
```

### 4. Reranker (`app/reranker.py`)

**Scoring Formula:**
```
score = (1 - distance) × 0.5 + word_overlap × 0.2 + phrase_match + table_boost
```

- Filters documents below threshold (0.25)
- Returns top 3 most relevant documents
- Boosts table rows containing query terms

### 5. Query Decomposition (`app/query_decomposition.py`)

For complex queries:
1. Decomposes into 2-5 atomic sub-questions
2. Retrieves documents for each sub-question
3. Aggregates and deduplicates contexts
4. Synthesizes comprehensive answer

### 6. Evaluation (`app/evaluation.py`)

**Metrics Implemented:**

| Metric | Method |
|--------|--------|
| Retrieval Accuracy | Semantic overlap with ground truth |
| Retrieval Precision | Relevant / Retrieved ratio |
| Contextual Accuracy | LLM judges answer grounding |
| Contextual Precision | LLM judges context relevance |
| Answer Relevancy | LLM judges question-answer alignment |
| Faithfulness | LLM judges factual accuracy |

---

## Optimizations

### Performance Improvements Applied

| Optimization | Before | After | Impact |
|--------------|--------|-------|--------|
| **Hybrid Search** | Vector only | Vector + BM25 | +200% retrieval for tables |
| **Row-based Tables** | Chunked text | Per-row docs | Precise product retrieval |
| **Document Reranking** | No filtering | Relevance scoring | Removes noise |
| **Chunk Size Tuning** | 1000 chars | 600 text, 300 table | Better precision |
| **Model Upgrade** | llama3.2 (2GB) | qwen2.5:7b (4.7GB) | Better answer quality |

### Retrieval Score Improvement

| Metric | Initial | Optimized | Change |
|--------|---------|-----------|--------|
| Retrieval Accuracy | 30.0% | **90.0%** | +200% |
| Retrieval Precision | 28.3% | **85.8%** | +203% |

---

## Evaluation Results

### Final Evaluation Scores

| Metric | Score | Assessment |
|--------|-------|------------|
| Retrieval Accuracy | **90.0%** | Excellent |
| Retrieval Precision | **85.8%** | Excellent |
| Contextual Accuracy | 50.0% | Moderate |
| Contextual Precision | 32.5% | Needs improvement |
| Answer Relevancy | 51.0% | Moderate |
| Faithfulness | 50.0% | Moderate |

### Analysis

**Strong Points:**
- Retrieval metrics (90%+) indicate documents are found correctly
- Hybrid search handles both semantic and keyword queries
- Row-based table processing enables precise data retrieval

**Areas for Improvement:**
- Contextual metrics limited by local LLM capabilities
- LLM-based evaluation can be inconsistent
- Larger models would improve answer quality

### Sample Queries (Verified Working)

| Query | Answer |
|-------|--------|
| "What is the price of the Wireless Mouse?" | $49.99 |
| "Who founded TechFlow Solutions?" | Sarah Chen and Marcus Rodriguez in 2018 |
| "How much does the Ergonomic Office Chair cost?" | $349.99 |
| "Compare prices of Office Chair and Keyboard" | Chair: $349.99, Keyboard: $129.99, difference: $220 |

---

## Task Completion Summary

### Task 1: Document Ingestion & Retrieval ✅

| Requirement | Status |
|-------------|--------|
| LangChain/LangGraph framework | ✅ LangGraph state machine |
| Local LLM (Ollama) | ✅ qwen2.5:7b + llava:7b |
| Vector store (Weaviate) | ✅ Hybrid search enabled |
| Multi-format ingestion | ✅ PDF, DOCX, TXT, CSV, XLSX, PNG, JPG |
| FastAPI server | ✅ Full REST API + Web UI |
| Docker containerization | ✅ docker-compose with 3 services |

### Task 2: Evaluation Pipeline ✅

| Metric | Implementation |
|--------|----------------|
| Retrieval Accuracy | ✅ Semantic overlap calculation |
| Retrieval Precision | ✅ Relevant/Retrieved ratio |
| Contextual Accuracy | ✅ LLM-based judgment |
| Contextual Precision | ✅ LLM-based judgment |
| Answer Relevancy | ✅ LLM-based judgment |
| Faithfulness | ✅ LLM-based judgment |

### Task 3: Query Decomposition ✅

| Feature | Status |
|---------|--------|
| Query complexity analysis | ✅ LLM-based detection |
| Decomposition to sub-questions | ✅ 2-5 atomic questions |
| Parallel retrieval | ✅ Per sub-question |
| Context aggregation | ✅ Deduplication included |
| Answer synthesis | ✅ LLM-based synthesis |

### Task 4: Architecture Report ✅

This document serves as the complete architecture report including:
- System architecture diagrams
- Data flow descriptions
- Component details
- Optimization documentation
- Evaluation methodology and results

---

## Appendix: API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI interface |
| `/health` | GET | System health check |
| `/ingest/upload` | POST | Upload and ingest file |
| `/ingest/path` | POST | Ingest from path |
| `/query` | POST | Query documents |
| `/search` | POST | Search documents |
| `/clear` | POST | Clear all documents |
| `/evaluate/custom` | POST | Run evaluation |

### Quick Start

```bash
# Start services
docker-compose up -d

# Ingest sample data
curl -X POST http://localhost:8000/ingest/path \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/app/data/sample"}'

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the price of the Wireless Mouse?"}'

# Response: "The price of the Wireless Mouse Ergonomic is $49.99."
```
