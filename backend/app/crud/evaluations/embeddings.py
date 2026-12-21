"""Embedding constants and cosine similarity for fast (non-judged) evaluation runs."""

import numpy as np

EMBEDDING_MODEL = "text-embedding-3-large"


def calculate_cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Calculate cosine similarity between two vectors using numpy.

    Formula: similarity = dot(vec1, vec2) / (||vec1|| * ||vec2||)

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Cosine similarity score (range: -1 to 1, typically 0 to 1 for embeddings)
    """
    # Convert to numpy arrays
    v1 = np.array(vec1)
    v2 = np.array(vec2)

    # Calculate dot product
    dot_product = np.dot(v1, v2)

    # Calculate norms
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    # Handle edge case of zero vectors
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0

    # Calculate cosine similarity
    similarity = dot_product / (norm_v1 * norm_v2)

    return float(similarity)
