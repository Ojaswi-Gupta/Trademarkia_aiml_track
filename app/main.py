"""
FastAPI application — the main entry point for the Semantic Search service.

Endpoints:
  POST /query      — Semantic search with cache-aware query handling
  GET  /cache/stats — Current cache statistics
  DELETE /cache     — Flush cache and reset stats

Startup:
  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import os
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import (
    DATA_DIR,
    CLUSTER_ANALYSIS_PATH,
    CACHE_SIMILARITY_THRESHOLD,
)
from app.data_loader import load_dataset
from app.embedder import (
    embed_texts,
    store_in_chromadb,
    get_chroma_collection,
    save_embeddings,
    load_embeddings,
)
from app.clustering import (
    find_optimal_clusters,
    train_clustering,
    save_analysis,
    get_cluster_assignments,
)
from app.semantic_cache import SemanticCache
from app.search import handle_query

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global cache instance — lives for the lifetime of the application
cache = SemanticCache(similarity_threshold=CACHE_SIMILARITY_THRESHOLD)


def _run_setup_pipeline():
    """
    One-time setup pipeline: load data → embed → store → cluster.
    Skips steps that have already been completed (idempotent).
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # --- Step 1: Load and clean dataset ---
    logger.info("=" * 60)
    logger.info("SETUP PIPELINE — Step 1: Loading dataset")
    logger.info("=" * 60)
    texts, labels, indices = load_dataset()

    # --- Step 2: Generate or load embeddings ---
    logger.info("=" * 60)
    logger.info("SETUP PIPELINE — Step 2: Generating embeddings")
    logger.info("=" * 60)
    embeddings = load_embeddings()
    if embeddings is None or len(embeddings) != len(texts):
        embeddings = embed_texts(texts)
        save_embeddings(embeddings)
    else:
        logger.info("Using cached embeddings from disk")

    # --- Step 3: Store in ChromaDB ---
    logger.info("=" * 60)
    logger.info("SETUP PIPELINE — Step 3: Storing in ChromaDB")
    logger.info("=" * 60)
    store_in_chromadb(texts, embeddings, labels, indices)

    # --- Step 4: Fuzzy clustering ---
    logger.info("=" * 60)
    logger.info("SETUP PIPELINE — Step 4: Fuzzy clustering")
    logger.info("=" * 60)
    cluster_assignments = get_cluster_assignments()
    if cluster_assignments is None:
        # Find optimal number of clusters
        optimal_k, bic_analysis = find_optimal_clusters(embeddings)

        # Train final model
        cluster_probs, cluster_analysis = train_clustering(
            embeddings, optimal_k, labels
        )

        # Merge analyses and save
        full_analysis = {**bic_analysis, **cluster_analysis}
        save_analysis(full_analysis)

        logger.info(f"\nCluster Analysis Summary:")
        logger.info(f"  Optimal k: {optimal_k}")
        logger.info(f"  Avg purity: {cluster_analysis['summary']['avg_purity']}")
        logger.info(f"  Cross-cutting clusters: {cluster_analysis['summary']['cross_cutting_clusters']}")
        logger.info(f"  Avg entropy: {cluster_analysis['summary']['avg_entropy']}")
    else:
        logger.info("Using cached cluster assignments from disk")

    logger.info("=" * 60)
    logger.info("SETUP PIPELINE — Complete! Server is ready.")
    logger.info("=" * 60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle manager.
    Runs the setup pipeline on startup, cleanup on shutdown.
    """
    _run_setup_pipeline()
    yield
    logger.info("Server shutting down")


# --- FastAPI App ---
app = FastAPI(
    title="Trademarkia Semantic Search",
    description=(
        "Semantic search over the 20 Newsgroups corpus with fuzzy clustering "
        "and a cluster-partitioned semantic cache. Built for the Trademarkia "
        "AI & ML Engineer assessment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --- Request/Response Models ---
class QueryRequest(BaseModel):
    query: str

    class Config:
        json_schema_extra = {
            "example": {"query": "What is machine learning?"}
        }


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    result: dict
    dominant_cluster: int


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


# --- Endpoints ---
@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Semantic search with cache-aware query handling.

    1. Embeds the query using the same model as the corpus.
    2. Checks the semantic cache (cluster-partitioned, similarity-threshold based).
    3. On HIT: returns cached result with the matched query and similarity score.
    4. On MISS: searches ChromaDB, caches the result, and returns it.
    """
    result = handle_query(request.query, cache)
    return QueryResponse(**result)


@app.get("/cache/stats", response_model=CacheStatsResponse)
async def cache_stats_endpoint():
    """
    Returns current cache statistics: entries, hits, misses, hit rate.
    """
    stats = cache.get_stats()
    return CacheStatsResponse(**stats)


@app.delete("/cache")
async def cache_flush_endpoint():
    """
    Flushes the entire cache and resets all stats to zero.
    """
    cache.flush()
    return {"message": "Cache flushed successfully", "stats": cache.get_stats()}


@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    collection = get_chroma_collection()
    return {
        "status": "healthy",
        "documents_in_store": collection.count(),
        "cache_entries": cache.total_entries,
        "similarity_threshold": CACHE_SIMILARITY_THRESHOLD,
    }
