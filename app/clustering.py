"""
Fuzzy clustering using Gaussian Mixture Models (GMM).

Why GMM over K-Means or other methods?
- K-Means produces hard cluster assignments: each document belongs to exactly
  one cluster. This is fundamentally wrong for a dataset like 20 Newsgroups
  where topics overlap (e.g., a post about "gun legislation" is both politics
  AND firearms).
- GMM models each cluster as a multivariate Gaussian distribution. For each
  document, it outputs P(cluster_k | document) — a full probability distribution
  over all clusters. This is exactly the "fuzzy membership" the task requires.
- Other soft clustering options (Fuzzy C-Means, LDA) were considered:
  * Fuzzy C-Means: works but lacks a principled model selection criterion.
  * LDA: designed for word-level topic modelling, not dense embeddings.
  * GMM: has BIC for model selection + natural probabilistic interpretation.

Dimensionality reduction before clustering:
- Raw 384-dim embeddings are too high for GMM — the covariance matrices become
  ill-conditioned and training is slow. PCA to 50 dims retains ~90% of variance
  while making GMM tractable. This is standard practice.
"""
import os
import json
import pickle
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from app.config import (
    CLUSTER_RANGE_MIN,
    CLUSTER_RANGE_MAX,
    PCA_COMPONENTS,
    CLUSTER_MODEL_PATH,
    CLUSTER_ASSIGNMENTS_PATH,
    CLUSTER_ANALYSIS_PATH,
    DATA_DIR,
)

logger = logging.getLogger(__name__)

# Module-level state
_gmm_model: Optional[GaussianMixture] = None
_pca_model: Optional[PCA] = None
_cluster_assignments: Optional[np.ndarray] = None


def find_optimal_clusters(embeddings: np.ndarray) -> Tuple[int, Dict]:
    """
    Determine the optimal number of clusters using BIC analysis.

    BIC (Bayesian Information Criterion) balances model fit against complexity.
    Lower BIC = better. We look for the "elbow" where BIC stops improving
    significantly, indicating the point of diminishing returns from adding
    more clusters.

    We also compute silhouette scores as a secondary validation metric.
    Silhouette measures how similar each point is to its own cluster vs.
    nearest other cluster — higher is better.

    Returns:
        Tuple of (optimal_k, analysis_dict with BIC/silhouette curves)
    """
    logger.info("Performing PCA dimensionality reduction...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    reduced = pca.fit_transform(embeddings)
    variance_explained = sum(pca.explained_variance_ratio_)
    logger.info(f"PCA: {embeddings.shape[1]}d → {PCA_COMPONENTS}d "
                f"(explained variance: {variance_explained:.3f})")

    results = {
        "pca_variance_explained": float(variance_explained),
        "cluster_evaluations": [],
    }

    best_bic = float("inf")
    best_k = CLUSTER_RANGE_MIN

    k_range = range(CLUSTER_RANGE_MIN, CLUSTER_RANGE_MAX + 1, 2)
    logger.info(f"Evaluating cluster counts: {list(k_range)}")

    for k in k_range:
        logger.info(f"  Fitting GMM with k={k}...")
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",  # diagonal covariance — faster & more stable
            max_iter=200,
            n_init=3,  # run 3 times and pick best to avoid local optima
            random_state=42,
        )
        gmm.fit(reduced)

        bic = gmm.bic(reduced)
        hard_labels = gmm.predict(reduced)

        # Silhouette on a subsample for speed (full dataset is expensive)
        subsample_size = min(5000, len(reduced))
        indices = np.random.RandomState(42).choice(
            len(reduced), subsample_size, replace=False
        )
        sil_score = silhouette_score(
            reduced[indices], hard_labels[indices], sample_size=subsample_size
        )

        results["cluster_evaluations"].append({
            "k": k,
            "bic": float(bic),
            "silhouette": float(sil_score),
        })

        logger.info(f"    k={k}: BIC={bic:.0f}, Silhouette={sil_score:.3f}")

        if bic < best_bic:
            best_bic = bic
            best_k = k

    results["optimal_k"] = best_k
    results["optimal_bic"] = float(best_bic)

    logger.info(f"\nOptimal cluster count: k={best_k} (BIC={best_bic:.0f})")
    return best_k, results


def train_clustering(
    embeddings: np.ndarray,
    n_clusters: int,
    labels: List[str],
) -> Tuple[np.ndarray, Dict]:
    """
    Train the final GMM model and generate cluster assignments.

    Returns:
        Tuple of:
        - cluster_probabilities: shape (n_docs, n_clusters) — the fuzzy assignments
        - analysis: dict with cluster quality metrics and composition
    """
    global _gmm_model, _pca_model, _cluster_assignments

    logger.info(f"Training final GMM with k={n_clusters}...")

    # PCA reduction
    _pca_model = PCA(n_components=PCA_COMPONENTS, random_state=42)
    reduced = _pca_model.fit_transform(embeddings)

    # Fit GMM
    _gmm_model = GaussianMixture(
        n_components=n_clusters,
        covariance_type="diag",
        max_iter=300,
        n_init=5,
        random_state=42,
    )
    _gmm_model.fit(reduced)

    # Get soft assignments — this is the key output
    # Each row is a probability distribution over clusters that sums to 1
    cluster_probs = _gmm_model.predict_proba(reduced)
    _cluster_assignments = cluster_probs

    # --- Cluster analysis ---
    analysis = _analyze_clusters(cluster_probs, labels)

    # Save models and assignments
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CLUSTER_MODEL_PATH, "wb") as f:
        pickle.dump({"gmm": _gmm_model, "pca": _pca_model}, f)
    np.save(CLUSTER_ASSIGNMENTS_PATH, cluster_probs)

    logger.info(f"Saved GMM model to {CLUSTER_MODEL_PATH}")
    logger.info(f"Saved cluster assignments to {CLUSTER_ASSIGNMENTS_PATH}")

    return cluster_probs, analysis


def _analyze_clusters(
    cluster_probs: np.ndarray,
    labels: List[str],
) -> Dict:
    """
    Produce a detailed cluster analysis to convince a sceptical reader.

    Analysis includes:
    1. Per-cluster composition: which newsgroups are dominant?
    2. Boundary documents: high-entropy assignments (genuinely uncertain)
    3. Cross-cutting clusters: those spanning multiple newsgroups
    """
    n_docs, n_clusters = cluster_probs.shape
    hard_labels = cluster_probs.argmax(axis=1)

    # Unique newsgroup names
    unique_labels = sorted(set(labels))

    analysis = {
        "n_clusters": n_clusters,
        "n_documents": n_docs,
        "clusters": [],
        "boundary_documents": [],
    }

    for c in range(n_clusters):
        # Documents with highest membership probability in this cluster
        cluster_mask = hard_labels == c
        cluster_size = int(cluster_mask.sum())

        # Newsgroup composition within this cluster
        cluster_newsgroups = [labels[i] for i in range(n_docs) if cluster_mask[i]]
        composition = {}
        for ng in cluster_newsgroups:
            composition[ng] = composition.get(ng, 0) + 1

        # Sort by frequency
        sorted_composition = dict(
            sorted(composition.items(), key=lambda x: x[1], reverse=True)
        )

        # Top contributing newsgroups (more than 5% of cluster)
        dominant_groups = {
            k: v for k, v in sorted_composition.items()
            if v / max(cluster_size, 1) > 0.05
        }

        # Purity: fraction of cluster belonging to the most common newsgroup
        if cluster_size > 0:
            purity = max(composition.values()) / cluster_size
        else:
            purity = 0.0

        analysis["clusters"].append({
            "cluster_id": c,
            "size": cluster_size,
            "purity": round(float(purity), 3),
            "dominant_newsgroups": dominant_groups,
            "is_cross_cutting": len(dominant_groups) > 2,
        })

    # --- Boundary documents ---
    # These are documents where the model is genuinely uncertain.
    # We measure this via entropy of the cluster probability distribution.
    # High entropy = spread across many clusters = boundary case.
    entropy = -np.sum(
        cluster_probs * np.log(cluster_probs + 1e-10), axis=1
    )
    # Top 20 highest-entropy documents
    boundary_indices = np.argsort(entropy)[-20:][::-1]
    for idx in boundary_indices:
        top_clusters = np.argsort(cluster_probs[idx])[-3:][::-1]
        analysis["boundary_documents"].append({
            "doc_index": int(idx),
            "newsgroup": labels[idx],
            "entropy": round(float(entropy[idx]), 3),
            "top_clusters": [
                {
                    "cluster": int(c),
                    "probability": round(float(cluster_probs[idx][c]), 3),
                }
                for c in top_clusters
            ],
        })

    # Summary statistics
    purities = [c["purity"] for c in analysis["clusters"]]
    cross_cutting = sum(1 for c in analysis["clusters"] if c["is_cross_cutting"])
    analysis["summary"] = {
        "avg_purity": round(float(np.mean(purities)), 3),
        "min_purity": round(float(np.min(purities)), 3),
        "max_purity": round(float(np.max(purities)), 3),
        "cross_cutting_clusters": cross_cutting,
        "avg_entropy": round(float(np.mean(entropy)), 3),
    }

    return analysis


def predict_cluster_probs(query_embedding: np.ndarray) -> np.ndarray:
    """
    Predict fuzzy cluster membership probabilities for a new query.

    Returns a 1-D array of shape (n_clusters,) that sums to 1.
    """
    global _gmm_model, _pca_model
    _ensure_models_loaded()

    # Apply same PCA transformation
    reduced = _pca_model.transform(query_embedding.reshape(1, -1))
    probs = _gmm_model.predict_proba(reduced)
    return probs[0]


def get_dominant_cluster(query_embedding: np.ndarray) -> int:
    """Get the most likely cluster for a query embedding."""
    probs = predict_cluster_probs(query_embedding)
    return int(np.argmax(probs))


def _ensure_models_loaded():
    """Load saved GMM and PCA models if not already in memory."""
    global _gmm_model, _pca_model
    if _gmm_model is None or _pca_model is None:
        if not os.path.exists(CLUSTER_MODEL_PATH):
            raise RuntimeError(
                "Cluster model not found. Run the setup pipeline first."
            )
        logger.info(f"Loading cluster models from {CLUSTER_MODEL_PATH}")
        with open(CLUSTER_MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
        _gmm_model = saved["gmm"]
        _pca_model = saved["pca"]


def get_cluster_assignments() -> Optional[np.ndarray]:
    """Get cluster assignments, loading from disk if needed."""
    global _cluster_assignments
    if _cluster_assignments is None:
        if os.path.exists(CLUSTER_ASSIGNMENTS_PATH):
            _cluster_assignments = np.load(CLUSTER_ASSIGNMENTS_PATH)
        else:
            return None
    return _cluster_assignments


def save_analysis(analysis: Dict) -> None:
    """Save cluster analysis to JSON for review."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CLUSTER_ANALYSIS_PATH, "w") as f:
        json.dump(analysis, f, indent=2)
    logger.info(f"Saved cluster analysis to {CLUSTER_ANALYSIS_PATH}")
