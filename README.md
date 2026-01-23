# CPU-Only Low-Latency RAG System

## 🎯 Goal
Reduce RAG response latency + memory cost by 3–10× on CPU-only systems

## 🚀 Quick Start

### 1. Setup Environment
`ash
# Clone and navigate
cd rag-latency-demo

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
2. Download Sample Data & Models
bash
# Download test documents (small dataset)
python scripts/download_sample_data.py

# Download quantized model
python scripts/download_model.py
3. Initialize the System
bash
# Build FAISS index and embeddings
python scripts/initialize_rag.py
4. Start the API Server
bash
python -m app.main
5. Test the System
bash
# Using curl
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?", "use_optimized": true}'

# Get metrics
curl "http://localhost:8000/metrics"
📊 Before vs After Comparison
Stage    Naive RAG    Optimized RAG
Embeddings    Recomputed    Cached
Retrieval    Brute FAISS    Filtered + Top-K
Prompt    Bloated    Compressed
Inference    Full Precision    Quantized
Total Latency    Slow    Fast
🏗️ Architecture
Core Components
Embedding Cache: SQLite-based embedding storage

Intelligent Chunking: Semantic-aware document splitting

Two-Stage Retrieval: Keyword filter → FAISS similarity

Dynamic Top-K: Adaptive retrieval based on query complexity

Quantized Inference: GGUF models for CPU optimization

Async Pipeline: Non-blocking FastAPI endpoints

Optimization Techniques
✅ Embedding caching (disk + RAM)

✅ Pre-filtering before FAISS search

✅ Dynamic chunk retrieval

✅ Prompt compression/truncation

✅ Quantized model inference (GGUF)

✅ Warm model loading

✅ Async request processing

📈 Performance Metrics
The system tracks:

End-to-end latency (ms)

Memory consumption (MB)

Embedding time

Retrieval time

Generation time

Chunks used per query

🔧 Configuration
Edit config.py to adjust:

Model choices (Qwen2-0.5B, TinyLlama, Phi-2)

Chunk sizes and overlap

Cache settings

Performance parameters

📁 Project Structure
text
rag-latency-demo/
├── app/
│   ├── main.py              # FastAPI server
│   ├── rag_naive.py         # Baseline implementation
│   ├── rag_optimized.py    # Optimized implementation
│   └── metrics.py          # Performance tracking
├── data/                   # Documents & indexes
├── models/                # GGUF models
├── scripts/              # Setup utilities
├── requirements.txt
└── config.py
🎯 Target Performance
Metric    Naive RAG    Optimized RAG    Improvement
Latency    2000-5000ms    200-500ms    3-10×
Memory    500-1000MB    50-150MB    3-10×
Throughput    1-2 QPS    5-10 QPS    3-5×
🔍 Monitoring
Access real-time metrics:

GET /metrics - Performance statistics

POST /reset_metrics - Clear metrics

Auto-saved to data/metrics.csv

🤝 Contributing
This is a demonstration system showcasing CPU-optimized RAG techniques for sales and engineering audiences.
