# Trademarkia Semantic Search System

A lightweight semantic search system over the **20 Newsgroups** dataset (~20,000 news posts, 20 categories) featuring fuzzy clustering, a custom semantic cache, and a FastAPI service.

## Architecture

```
Query → Embed (all-MiniLM-L6-v2) → GMM Cluster Assignment
  → Semantic Cache Lookup (cluster-partitioned)
    → HIT:  Return cached result
    → MISS: Search ChromaDB → Cache result → Return
```

## Quick Start

### 1. Create virtual environment & install dependencies

```bash
cd P_backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On first startup, the server will automatically:
1. Download & clean the 20 Newsgroups dataset
2. Generate embeddings (~2-5 minutes)
3. Store embeddings in ChromaDB
4. Perform BIC analysis to find optimal cluster count
5. Train GMM fuzzy clustering model

Subsequent startups load cached data from `data/`.

### 3. Test the API

```bash
# Semantic search (cache miss)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'

# Similar query (should be cache hit)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me about ML"}'

# Cache stats
curl http://localhost:8000/cache/stats

# Flush cache
curl -X DELETE http://localhost:8000/cache
```

### 4. Interactive API docs

Visit [http://localhost:8000/docs](http://localhost:8000/docs) for Swagger UI.

---

## Docker (Optional)

```bash
docker build -t trademarkia-search .
docker run -p 8000:8000 trademarkia-search

# Or with docker-compose:
docker-compose up --build
```

---

## Design Decisions

### Embedding Model: `all-MiniLM-L6-v2`
- **384 dimensions**, ~80MB model size
- Trained on 1B+ sentence pairs, optimised for cosine similarity
- 5x faster than `all-mpnet-base-v2` with only ~2% quality drop
- Best fit for a **lightweight** system requirement

### Vector Database: ChromaDB
- **Embedded** (in-process) — no external server
- Persistent storage to disk
- Native cosine similarity search with metadata filtering
- Simpler than FAISS (no metadata), lighter than Qdrant/Weaviate

### Fuzzy Clustering: Gaussian Mixture Model (GMM)
- Produces **probability distributions** per document (not hard labels)
- A gun legislation post might get: P(politics)=0.4, P(firearms)=0.35, P(law)=0.25
- Cluster count determined by **BIC analysis** (data-driven, not arbitrary)
- PCA reduction (384d → 50d) before GMM to avoid curse of dimensionality

### Semantic Cache: Cluster-Partitioned, Threshold-Based
- **No Redis, Memcached, or caching libraries** — built from scratch
- Partitioned by dominant cluster → lookup is O(n/k) instead of O(n)
- Cosine similarity threshold determines hit/miss

### The Tunable Decision: Similarity Threshold

This is the critical parameter that determines cache behavior:

| Threshold | Behavior | Trade-off |
|-----------|----------|-----------|
| 0.70–0.80 | Aggressive | High hit rate, risk of false positive matches |
| **0.85** (default) | **Balanced** | Catches paraphrases, rejects unrelated queries |
| 0.92–0.99 | Conservative | Only near-exact duplicates; many misses |

**What each threshold reveals about the system:**

At **0.85**, "What is ML?" matches "Tell me about machine learning" (sim ≈ 0.87) but not "What is deep learning?" (sim ≈ 0.82). This tells us the embedding space has approximately 0.05–0.08 cosine distance between paraphrases and 0.15+ between related-but-distinct concepts.

At **0.70**, the cache becomes too permissive — "space exploration" might match "astronomy research" even though the nuance matters. At **0.95**, even slight rephrasing causes a miss, making the cache nearly useless.

The threshold is a lens into the **geometry of the embedding space**: how tightly paraphrases cluster vs. how much semantic distance separates related topics.

---

## Data Cleaning Decisions

Each cleaning step is justified in `app/data_loader.py`:

1. **Strip email headers** — sender info/routing metadata, not semantics
2. **Remove quoted replies** (`>`, `|`, `:` prefixed lines) — duplicates
3. **Remove signature blocks** (after `-- `) — personal boilerplate
4. **Remove email addresses & URLs** — noise for embeddings
5. **Discard posts < 50 chars** — no semantic signal

---

## API Reference

### `POST /query`
```json
// Request
{ "query": "What is machine learning?" }

// Response
{
  "query": "What is machine learning?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": {
    "top_matches": [...],
    "cluster_distribution": [
      {"cluster_id": 3, "probability": 0.4521},
      {"cluster_id": 7, "probability": 0.2103},
      {"cluster_id": 12, "probability": 0.1089}
    ]
  },
  "dominant_cluster": 3
}
```

### `GET /cache/stats`
```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

### `DELETE /cache`
Flushes all cached entries and resets statistics.

---

## Project Structure

```
P_backend/
├── app/
│   ├── __init__.py          # Package init
│   ├── main.py              # FastAPI app + endpoints + startup pipeline
│   ├── config.py            # All tunable parameters
│   ├── data_loader.py       # Dataset loading & cleaning
│   ├── embedder.py          # Embedding model + ChromaDB operations
│   ├── clustering.py        # GMM fuzzy clustering + analysis
│   ├── semantic_cache.py    # Custom semantic cache (from scratch)
│   └── search.py            # Search orchestrator
├── data/                    # Generated at runtime (embeddings, models, DB)
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container build
├── docker-compose.yml       # Container orchestration
└── README.md                # This file
```
