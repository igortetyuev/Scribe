"""Direct HTTP clients for semantic embeddings and Qdrant."""

from scribe.semantic.embedding import EmbeddingClient
from scribe.semantic.errors import SemanticError
from scribe.semantic.qdrant import QdrantClient

__all__ = ["EmbeddingClient", "QdrantClient", "SemanticError"]
