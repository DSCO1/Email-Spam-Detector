"""
Sentence-BERT embedding wrapper using sentence-transformers.
"""

from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDER_INSTANCE = None


def get_embedding_model() -> SentenceTransformer:
    """Get singleton instance of the SentenceTransformer model."""
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        _EMBEDDER_INSTANCE = SentenceTransformer(MODEL_NAME)
    return _EMBEDDER_INSTANCE


def generate_text_embeddings(
    texts: Union[str, List[str]],
    batch_size: int = 64,
    show_progress: bool = False
) -> np.ndarray:
    """Generate dense embeddings for a string or list of strings."""
    model = get_embedding_model()
    if isinstance(texts, str):
        texts = [texts]
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings
