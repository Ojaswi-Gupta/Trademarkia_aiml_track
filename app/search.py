"""
Search logic — ties together embedding, clustering, cache, and vector DB.

This module is the orchestrator:
  query text → embed → cluster assignment → cache check → (vector search if miss)
"""
import logging
from typing import Dict

import numpy as np

from app.embedder import embed_query, search_similar
from app.clustering import get_dominant_cluster, predict_cluster_probs
from app.semantic_cache import SemanticCache

logger = logging.getLogger(__name__)


def handle_query(query: str, cache: SemanticCache) -> Dict:
    """
    Process a search query through the full pipeline:

    1. Embed the query using the same model used for the corpus
    2. Determine its dominant cluster via GMM
    3. Check if a semantically similar query is cached
    4. On HIT: return the cached result
    5. On MISS: search ChromaDB, format the result, and cache it

    Returns the response dict matching the API schema.
    """
    # Step 1: Embed the query
    query_embedding = embed_query(query)

    # Step 2: Get cluster assignment
    dominant_cluster = get_dominant_cluster(query_embedding)
    cluster_probs = predict_cluster_probs(query_embedding)

    # Step 3: Check cache
    cache_result = cache.lookup(query_embedding, dominant_cluster)

    if cache_result is not None:
        # Cache HIT — return stored result without recomputing
        cached_entry, similarity_score = cache_result
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": cached_entry.query_text,
            "similarity_score": round(float(similarity_score), 4),
            "result": cached_entry.result,
            "dominant_cluster": dominant_cluster,
        }

    # Step 4: Cache MISS — search ChromaDB for relevant documents
    search_results = search_similar(query_embedding, n_results=5)

    # Format the search results
    result = _format_search_results(search_results, cluster_probs)

    # Step 5: Store in cache for future lookups
    cache.store(
        query_text=query,
        query_embedding=query_embedding,
        result=result,
        dominant_cluster=dominant_cluster,
    )

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": dominant_cluster,
    }


def _format_search_results(
    raw_results: dict,
    cluster_probs: np.ndarray,
) -> dict:
    """
    Format ChromaDB search results into a clean response.

    Includes the top matching documents with their similarity scores,
    newsgroup labels, and the query's cluster distribution (showing
    the fuzzy membership that makes the system interesting).
    """
    documents = raw_results.get("documents", [[]])[0]
    metadatas = raw_results.get("metadatas", [[]])[0]
    distances = raw_results.get("distances", [[]])[0]

    matches = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB returns distances (lower = more similar for cosine).
        # Convert to similarity: sim = 1 - distance for cosine distance.
        similarity = round(1.0 - dist, 4) if dist is not None else None
        matches.append({
            "text": doc[:500],  # Truncate long documents
            "newsgroup": meta.get("newsgroup", "unknown"),
            "similarity": similarity,
        })

    # Top 3 cluster memberships for the query (showing fuzzy nature)
    top_clusters = np.argsort(cluster_probs)[-3:][::-1]
    cluster_distribution = [
        {
            "cluster_id": int(c),
            "probability": round(float(cluster_probs[c]), 4),
        }
        for c in top_clusters
    ]

    return {
        "top_matches": matches,
        "cluster_distribution": cluster_distribution,
    }
