"""
Embedding generation and ChromaDB vector store operations.

Model choice: all-MiniLM-L6-v2
- 384-dimensional embeddings, ~80MB model size
- Trained on 1B+ sentence pairs from diverse sources
- Optimised for semantic similarity via cosine distance
- 5x faster than all-mpnet-base-v2 with only ~2% quality drop on STS benchmarks
- Perfect fit for a "lightweight" system requirement

Vector DB choice: ChromaDB
- Embedded (in-process) — no external server to manage
- Persistent storage to disk — survives restarts
- Native cosine similarity search
- Metadata filtering support — useful for filtered retrieval by category, cluster, etc.
- Simpler than FAISS (which lacks metadata) and lighter than Qdrant/Weaviate (external servers)
"""
import os
import logging
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from app.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_BATCH_SIZE,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDINGS_CACHE_PATH,
    DATA_DIR,
)

logger = logging.getLogger(__name__)

# Module-level singletons (initialised lazily)
_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.ClientAPI] = None
_collection = None


def get_model() -> SentenceTransformer:
    """Get or initialise the sentence transformer model (singleton)."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded successfully")
    return _model


def get_chroma_collection():
    """Get or initialise the ChromaDB collection (singleton)."""
    global _chroma_client, _collection
    if _collection is None:
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        logger.info(f"Initialising ChromaDB at: {CHROMA_PERSIST_DIR}")
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        _collection = _chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        logger.info(f"ChromaDB collection '{CHROMA_COLLECTION_NAME}' ready "
                     f"({_collection.count()} documents)")
    return _collection


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Uses batched encoding for memory efficiency on large corpora.
    Returns a numpy array of shape (n_texts, embedding_dim).
    """
    model = get_model()
    logger.info(f"Embedding {len(texts)} texts in batches of {EMBEDDING_BATCH_SIZE}...")
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2-normalise so dot product = cosine similarity
    )
    return np.array(embeddings)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string. Returns a 1-D numpy array of shape (embedding_dim,).
    """
    model = get_model()
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )
    return np.array(embedding[0])


def store_in_chromadb(
    texts: List[str],
    embeddings: np.ndarray,
    labels: List[str],
    original_indices: List[int],
) -> None:
    """
    Store documents with their embeddings and metadata in ChromaDB.

    Each document is stored with:
    - id: unique document identifier
    - embedding: dense vector representation
    - document: the cleaned text (for retrieval)
    - metadata: original newsgroup label and index (for evaluation)
    """
    collection = get_chroma_collection()

    # Check if data is already loaded
    if collection.count() > 0:
        logger.info(f"ChromaDB already contains {collection.count()} documents — skipping insert")
        return

    logger.info(f"Inserting {len(texts)} documents into ChromaDB...")

    # ChromaDB has a batch size limit; insert in chunks
    batch_size = 500
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch_ids = [f"doc_{original_indices[i]}" for i in range(start, end)]
        batch_embeddings = embeddings[start:end].tolist()
        batch_documents = texts[start:end]
        batch_metadata = [
            {"newsgroup": labels[i], "original_index": original_indices[i]}
            for i in range(start, end)
        ]

        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_documents,
            metadatas=batch_metadata,
        )

        if (end) % 5000 == 0 or end == len(texts):
            logger.info(f"  Inserted {end}/{len(texts)} documents")

    logger.info(f"ChromaDB now contains {collection.count()} documents")


def search_similar(query_embedding: np.ndarray, n_results: int = 5) -> dict:
    """
    Search ChromaDB for documents most similar to the query embedding.

    Returns the top n_results documents with their distances, texts, and metadata.
    """
    collection = get_chroma_collection()
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return results


def save_embeddings(embeddings: np.ndarray) -> None:
    """Save embeddings to disk for reuse (avoids re-computing on restart)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(EMBEDDINGS_CACHE_PATH, embeddings)
    logger.info(f"Saved embeddings to {EMBEDDINGS_CACHE_PATH}")


def load_embeddings() -> Optional[np.ndarray]:
    """Load cached embeddings from disk, or None if not found."""
    if os.path.exists(EMBEDDINGS_CACHE_PATH):
        logger.info(f"Loading cached embeddings from {EMBEDDINGS_CACHE_PATH}")
        return np.load(EMBEDDINGS_CACHE_PATH)
    return None
