# MCNP5 RAG Agent

Retrieval-Augmented Generation (RAG) assistant for MCNP5 — the Monte Carlo N-Particle transport code. Retrieves knowledge from MCNP5 documentation to answer questions, generate input files, and diagnose runtime errors.

## Architecture

```
[PDF Documents] --> [DocumentParser] --> [Parent-Child Chunking] --> [IndexBuilder (ChromaDB + BM25)]
                                                                              |
[User Query] --> [HybridRetriever (vector + BM25 + RRF fusion)] --> [DeepSeek LLM] --> [Answer]
                                                                              |
[Error Message] --> [ErrorKnowledgeBase (regex matching)] --> [Diagnosis + Fix Suggestions]
```

### Pipeline Stages

| Stage | Module | Description |
|-------|--------|-------------|
| **Ingestion** | `src/data_ingestion/document_parser.py` | Multi-backend PDF parsing (LlamaCloud -> LlamaParse -> PyPDF), with DOCX/PPTX/TXT support. Caches results to `knowledge_base/parsed/`. |
| **Chunking** | `src/data_ingestion/chunking.py` | Parent-child chunking via tiktoken. Parent chunks (~3000 chars) preserve chapter context; child chunks (~256 chars) enable precise retrieval. Tracks page ranges per chunk. |
| **Indexing** | `src/data_ingestion/index_builder.py` | Dual index: ChromaDB vector index (HuggingFace `bge-base-en-v1.5`) + BM25 keyword index (rank-bm25). Supports reset, incremental add, and persistence. |
| **Retrieval** | `src/retrieval/retriever.py` | Hybrid vector + BM25 retrieval with Reciprocal Rank Fusion (90% weighted similarity + 10% rank fusion). Includes query expansion and parent-child context enrichment. |
| **Error Diagnosis** | `src/retrieval/error_knowledge_base.py` | Regex-based matching against 8 predefined MCNP5 error patterns (syntax, geometry, material, source). Returns causes, fix suggestions, and reference sections. |
| **QA** | `deepseek_rag_qa.py` | Interactive terminal Q&A connecting the retriever to DeepSeek LLM via OpenAI-compatible API, with source citations. |

## Project Structure

```
rag/
├── src/
│   ├── data_ingestion/       # Document parsing, chunking, index building
│   │   ├── document_parser.py
│   │   ├── chunking.py
│   │   └── index_builder.py
│   ├── retrieval/            # Hybrid retrieval + error knowledge base
│   │   ├── retriever.py
│   │   └── error_knowledge_base.py
│   └── utils/                # Configuration and logging
│       ├── config.py
│       └── logger.py
├── knowledge_base/
│   ├── documents/            # Source PDFs / documents
│   ├── parsed/               # Cached parse results (JSON + TXT)
│   ├── vector_db/            # ChromaDB + BM25 index files
│   └── error_db/             # Error knowledge base JSON
├── deepseek_rag_qa.py        # Interactive Q&A application
├── test_stage1.py            # Comprehensive Stage 1 test suite
├── pyproject.toml            # Project metadata and dependencies
└── uv.lock                   # Locked dependency versions
```

## Key Technical Decisions

- **Parent-child chunking**: Child chunks provide precision; parent chunks provide context. The most important architectural decision in the retrieval pipeline.
- **Dual-index hybrid retrieval**: Vector search (semantic) + BM25 (lexical) with RRF fusion, combining complementary strengths.
- **Multi-backend PDF parsing**: Graceful degradation from paid (LlamaCloud) to free (PyPDF) backends.
- **Cache-after-parse**: All parse results are persisted to disk, decoupling parsing from indexing.
- **Convenience functions**: Every major class has a module-level helper (e.g., `parse_document()`, `create_retriever()`).

## Dependencies

| Category | Technology |
|----------|------------|
| RAG Framework | LlamaIndex 0.10+ |
| Vector Database | ChromaDB 0.4+ (SQLite3-backed) |
| Embeddings | HuggingFace `BAAI/bge-base-en-v1.5` |
| Keyword Search | rank-bm25 |
| Token Counting | tiktoken (`cl100k_base`) |
| LLM | DeepSeek-V4-Flash (via OpenAI-compatible API) |
| PDF Parsing | PyPDF 3.0+, LlamaParse (optional), LlamaCloud (optional) |
| Config | pydantic-settings, python-dotenv |
| Logging | loguru |
| Package Manager | UV |

## Setup

### Prerequisites

- Python 3.10+
- [UV](https://github.com/astral-sh/uv) package manager

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd rag

# Create .env file with API keys
cat > .env << 'EOF'
DEEPSEEK_API_KEY=sk-your-api-key-here
EOF

# Install dependencies
uv sync
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `DEEPSEEK_API_KEY` | Yes | DeepSeek API key |
| `OPENAI_API_KEY` | No | OpenAI API key (fallback) |
| `HUGGINGFACE_TOKEN` | No | HuggingFace token for gated models |

Key configuration lives in [src/utils/config.py](src/utils/config.py) and can be overridden via environment variables.

## Usage

### Build the Knowledge Base

```python
from src.data_ingestion import parse_document, chunk_document, build_index_from_chunks

# Parse a document
result = parse_document("knowledge_base/documents/manual.pdf")

# Chunk it
chunks = chunk_document(
    result["text"],
    metadata=result["metadata"],
    source_type="manual",
    filename="manual.pdf",
    topic="geometry"
)

# Build indexes (ChromaDB + BM25)
builder = build_index_from_chunks(chunks, reset=True)
```

### Run the Test Suite

```bash
python test_stage1.py
```

### Interactive Q&A

```bash
python deepseek_rag_qa.py
```

### Query Retrieval Programmatically

```python
from src.retrieval import create_retriever

retriever = create_retriever()
results = retriever.hybrid_search("How to define a sphere surface?", top_k=3)

for r in results:
    print(f"Score: {r.score:.3f}  |  {r.text[:200]}...")
```

### Error Diagnosis

```python
from src.retrieval import create_error_knowledge_base

ekb = create_error_knowledge_base()
diagnosis = ekb.diagnose_error("Error: continuation line expected after column 80")

if diagnosis["matched"]:
    print(f"Type: {diagnosis['error_type']}")
    print(f"Fix: {diagnosis['fix_suggestions'][0]}")
```

## Development Status

**Stage 1 (Complete)** — Infrastructure and knowledge base:
- [x] Environment configuration and logging
- [x] Document parsing (PDF, DOCX, PPTX, TXT)
- [x] Parent-child chunking with page tracking
- [x] Dual index (ChromaDB + BM25) with persistence
- [x] Hybrid retrieval with RRF fusion
- [x] Error knowledge base (8 patterns)

**Planned** — Future stages:
- LangChain Agent orchestration layer
- MCNP5 input file generation and validation
- MCNP5 execution wrapper and output parser
- Automated debug loop (generate -> run -> fail -> fix)

## License

MIT License
