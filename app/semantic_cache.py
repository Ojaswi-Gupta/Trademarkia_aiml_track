"""
Semantic Cache — built entirely from scratch, no Redis/Memcached/caching libraries.

Architecture:
  The cache is partitioned by cluster ID (from the GMM fuzzy clustering).
  Each partition holds a list of CacheEntry objects. On a new query:
    1. Embed the query
    2. Identify its dominant cluster via the GMM model
    3. Search ONLY that cluster's cache partition for a similar cached query
    4. If cosine similarity > threshold → cache HIT → return cached result
    5. Otherwise → cache MISS → compute result, store in the partition

Why cluster-based partitioning?
  - A naive cache would scan ALL entries on every lookup: O(n).
  - By partitioning into k clusters, the average lookup scans O(n/k) entries.
  - For k=20 clusters and 10,000 cached queries, that's 500 comparisons
    instead of 10,000 — a 20x speedup.
  - The partitioning is semantically meaningful: queries in different clusters
    are unlikely to match, so skipping them loses almost nothing.

The tunable decision — CACHE_SIMILARITY_THRESHOLD:
  This single parameter controls the semantic tolerance of the cache.
  It's the cosine similarity threshold above which two queries are considered
  "close enough" to share a result. This is the most critical design parameter:

  Threshold | Behaviour                    | Trade-off
  ----------|------------------------------|------------------------------------------
  0.70-0.80 | Aggressive caching           | High hit rate, but may return results for
            |                              | semantically different queries (false pos.)
  0.85-0.90 | Balanced                     | Catches paraphrases, rejects unrelated
  0.92-0.99 | Conservative                 | Only near-exact duplicates match;
            |                              | very few false positives, many misses
  1.00      | Exact match only             | Equivalent to a traditional hash cache

  Example at threshold = 0.85:
    "What is machine learning?"  vs  "Tell me about ML"           → 0.87 → HIT ✓
    "What is machine learning?"  vs  "What is deep learning?"     → 0.82 → MISS ✓
    "Best programming languages" vs  "Top coding languages"       → 0.89 → HIT ✓
    "Best programming languages" vs  "History of programming"     → 0.72 → MISS ✓

  The "interesting question" is not which threshold is best, but what each
  threshold reveals about the embedding space's geometry: how tightly
  paraphrases cluster vs. how much semantic distance exists between
  related-but-different queries.
"""
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import CACHE_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cached query-result pair."""
    query_text: str
    query_embedding: np.ndarray
    result: dict  # The search result to return
    dominant_cluster: int
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    """
    Cluster-partitioned semantic cache with cosine similarity lookup.

    Data structure:
      _partitions: Dict[int, List[CacheEntry]]
        Key = cluster ID, Value = list of cache entries in that partition.

    This is intentionally a simple, transparent data structure:
    - No LRU eviction (could be added for production)
    - No TTL/expiration (not needed for this demo)
    - Thread-safe enough for single-worker uvicorn (add locks for multi-worker)
    """

    def __init__(self, similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD):
        self._partitions: Dict[int, List[CacheEntry]] = {}
        self._similarity_threshold = similarity_threshold
        self._hit_count = 0
        self._miss_count = 0

    @property
    def total_entries(self) -> int:
        """Total number of cached entries across all partitions."""
        return sum(len(entries) for entries in self._partitions.values())

    @property
    def hit_count(self) -> int:
        return self._hit_count

    @property
    def miss_count(self) -> int:
        return self._miss_count

    @property
    def hit_rate(self) -> float:
        total = self._hit_count + self._miss_count
        return self._hit_count / total if total > 0 else 0.0

    def lookup(
        self,
        query_embedding: np.ndarray,
        dominant_cluster: int,
    ) -> Optional[Tuple[CacheEntry, float]]:
        """
        Check if a semantically similar query exists in the cache.

        Only searches the partition corresponding to the query's dominant cluster.
        This is the key efficiency optimisation — we skip all other partitions.

        Args:
            query_embedding: L2-normalised embedding of the incoming query
            dominant_cluster: the cluster ID from GMM prediction

        Returns:
            Tuple of (matching CacheEntry, similarity_score) if hit, else None.
        """
        partition = self._partitions.get(dominant_cluster, [])

        if not partition:
            self._miss_count += 1
            return None

        # Compute cosine similarity against all entries in this partition.
        # Since embeddings are L2-normalised, cosine sim = dot product.
        best_entry = None
        best_similarity = -1.0

        for entry in partition:
            similarity = float(np.dot(query_embedding, entry.query_embedding))
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        # Check if the best match exceeds our threshold
        if best_similarity >= self._similarity_threshold:
            self._hit_count += 1
            logger.info(
                f"Cache HIT: similarity={best_similarity:.3f} "
                f"(threshold={self._similarity_threshold}), "
                f"matched='{best_entry.query_text[:50]}...'"
            )
            return best_entry, best_similarity
        else:
            self._miss_count += 1
            logger.info(
                f"Cache MISS: best_similarity={best_similarity:.3f} "
                f"< threshold={self._similarity_threshold}"
            )
            return None

    def store(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        result: dict,
        dominant_cluster: int,
    ) -> None:
        """
        Store a new query-result pair in the appropriate cluster partition.
        """
        entry = CacheEntry(
            query_text=query_text,
            query_embedding=query_embedding,
            result=result,
            dominant_cluster=dominant_cluster,
        )

        if dominant_cluster not in self._partitions:
            self._partitions[dominant_cluster] = []

        self._partitions[dominant_cluster].append(entry)
        logger.info(
            f"Cached query in cluster {dominant_cluster} "
            f"(partition size: {len(self._partitions[dominant_cluster])})"
        )

    def get_stats(self) -> dict:
        """Return cache statistics for the /cache/stats endpoint."""
        return {
            "total_entries": self.total_entries,
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": round(self.hit_rate, 3),
        }

    def flush(self) -> None:
        """Clear the entire cache and reset all stats."""
        self._partitions.clear()
        self._hit_count = 0
        self._miss_count = 0
        logger.info("Cache flushed — all entries and stats reset")
