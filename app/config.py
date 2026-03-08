"""
Global configuration for the Semantic Search System.
All tunable parameters and paths are defined here for easy modification.
"""
import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_PERSIST_DIR = os.path.join(DATA_DIR, "chromadb")
CLUSTER_MODEL_PATH = os.path.join(DATA_DIR, "gmm_model.pkl")
CLUSTER_ASSIGNMENTS_PATH = os.path.join(DATA_DIR, "cluster_assignments.npy")
CLUSTER_ANALYSIS_PATH = os.path.join(DATA_DIR, "cluster_analysis.json")
EMBEDDINGS_CACHE_PATH = os.path.join(DATA_DIR, "embeddings.npy")

# --- Embedding Model ---
# all-MiniLM-L6-v2: 384-dim, ~80MB, excellent speed/quality trade-off.
# Trained on 1B+ sentence pairs, optimised for cosine similarity tasks.
# This is the best fit for a "lightweight" system — faster than mpnet/instructor
# models while still producing high-quality semantic representations.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --- ChromaDB ---
CHROMA_COLLECTION_NAME = "newsgroups"

# --- Clustering ---
# Range of cluster counts to evaluate via BIC.
# The 20 Newsgroups dataset has 20 nominal categories, but real semantic
# structure is messier — expect optimal k between 15 and 25.
CLUSTER_RANGE_MIN = 10
CLUSTER_RANGE_MAX = 30

# PCA dimensionality before GMM fitting.
# 384 dims is too high for GMM (curse of dimensionality) — we reduce to 50
# which captures ~90% of variance while making GMM tractable.
PCA_COMPONENTS = 50

# --- Semantic Cache ---
# The critical tunable parameter. This threshold determines whether a cached
# query is "close enough" to the incoming query to count as a hit.
#
# Trade-off analysis:
#   0.70-0.80 → Aggressive: high hit rate, but risks returning results for
#                semantically different queries (false positives).
#   0.85-0.90 → Balanced: catches paraphrases while avoiding bad matches.
#   0.92-0.99 → Conservative: only near-exact semantic duplicates hit.
#
# Default of 0.85 is a good starting point — catches "What is ML?" matching
# "Tell me about machine learning" while rejecting "What is deep learning?"
CACHE_SIMILARITY_THRESHOLD = 0.85

# --- Dataset Preprocessing ---
# Minimum character length for a post after cleaning.
# Posts shorter than this are discarded as they carry too little semantic signal.
MIN_POST_LENGTH = 50

# Batch size for embedding generation (balances memory vs speed).
EMBEDDING_BATCH_SIZE = 256
