# Data Directory

This directory contains sample documents for the RAG system.

## Sample Documents
- Technical overviews (AI, ML, Databases, Cloud, etc.)
- Markdown files for testing
- Text files converted from various sources

## Generated Files (Not tracked in git)
The following files are generated when the system runs:
- `faiss_index.bin` - FAISS vector index
- `docstore.db` - SQLite document store
- `embedding_cache.db` - SQLite embedding cache
- `metrics.csv`/`metrics.json` - Performance metrics
- Benchmark results

To regenerate these files, run:
1. `python scripts/download_sample_data.py`
2. `python scripts/initialize_rag.py`
3. Run any benchmark script

## Adding Your Own Data
Place text files (.txt, .md) in this directory and re-run initialization.
