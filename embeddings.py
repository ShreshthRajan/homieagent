"""
Embedding generation module using sentence-transformers.
Handles text embedding with caching for performance optimization.
"""

import logging
import hashlib
import time
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from config import get_config


logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Simple in-memory cache for embeddings with TTL."""

    def __init__(self, ttl_seconds: int = 300):
        self.cache: Dict[str, tuple[np.ndarray, float]] = {}
        self.ttl_seconds = ttl_seconds

    def get(self, key: str) -> Optional[np.ndarray]:
        """Get embedding from cache if not expired."""
        if key in self.cache:
            embedding, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl_seconds:
                return embedding
            else:
                # Expired, remove
                del self.cache[key]
        return None

    def set(self, key: str, embedding: np.ndarray):
        """Store embedding in cache with current timestamp."""
        self.cache[key] = (embedding, time.time())

    def clear(self):
        """Clear all cached embeddings."""
        self.cache.clear()


class EmbeddingGenerator:
    """
    Generates embeddings for activities using sentence-transformers.
    Includes caching and batch processing for performance.
    """

    def __init__(self):
        self.config = get_config()
        logger.info(f"Loading embedding model: {self.config.embedding_model}")

        # Load model (this downloads on first run, ~80MB)
        self.model = SentenceTransformer(self.config.embedding_model)

        # Initialize cache
        self.cache = EmbeddingCache(ttl_seconds=self.config.embedding_cache_ttl_seconds)

        logger.info(f"Embedding model loaded, dimension: {self.config.embedding_dimension}")

    def build_embedding_input(
        self,
        activity: Dict[str, Any],
        raw_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Construct rich text input for embedding that captures semantic meaning.

        This is CRITICAL for matching quality. Uses:
        1. raw_context.summary (LLM-generated semantic description) - KEY!
        2. Structured text (title, description)
        3. Metadata (creator, tags, category)
        4. Behavioral signals (engagement count, liked status)

        Args:
            activity: Activity dictionary from API
            raw_context: Raw context dictionary (with summary)

        Returns:
            Formatted text string for embedding
        """
        parts = []

        # 1. Use existing LLM summary (this is semantic enrichment already!)
        if raw_context and raw_context.get("summary"):
            parts.append(f"Summary: {raw_context['summary']}")

        # 2. Add structured content
        try:
            media = activity["media_info"]["display"]["text"]
            parts.append(f"Title: {media['long_title']}")

            if media.get('description'):
                # Truncate long descriptions
                desc = media['description'][:500]
                parts.append(f"Description: {desc}")

        except KeyError as e:
            logger.warning(f"Missing media info field: {e}")

        # 3. Add metadata for semantic context
        try:
            parts.append(f"Category: {activity['media_info']['data_source_category']}")
            parts.append(f"Source: {activity['media_info']['data_source_name']}")

            metadata = activity["media_info"].get("metadata")
            if metadata:
                if metadata.get("creator"):
                    parts.append(f"Creator: {metadata['creator']}")
                if metadata.get("tags"):
                    # Limit to first 10 tags
                    tags = metadata['tags'][:10]
                    parts.append(f"Tags: {', '.join(tags)}")

        except KeyError as e:
            logger.warning(f"Missing metadata field: {e}")

        # 4. Add behavioral signals
        try:
            engagement = activity["engagement_info"]
            parts.append(f"Engagement: {engagement['count']} times")
            if engagement["is_liked"]:
                parts.append("User liked this")

        except KeyError as e:
            logger.warning(f"Missing engagement info: {e}")

        return "\n".join(parts)

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key from text using hash."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def embed_text(self, text: str, use_cache: bool = True) -> np.ndarray:
        """
        Embed a single text string.

        Args:
            text: Input text
            use_cache: Whether to use caching

        Returns:
            Embedding vector as numpy array
        """
        if use_cache:
            cache_key = self._get_cache_key(text)
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for embedding")
                return cached

        # Generate embedding
        start_time = time.time()
        embedding = self.model.encode(text, convert_to_numpy=True)
        elapsed = time.time() - start_time

        logger.debug(f"Generated embedding in {elapsed:.3f}s")

        if use_cache:
            self.cache.set(cache_key, embedding)

        return embedding

    def embed_activities(
        self,
        activities: List[Dict[str, Any]],
        raw_contexts: Dict[str, Optional[Dict[str, Any]]],
        use_cache: bool = True
    ) -> List[np.ndarray]:
        """
        Embed multiple activities efficiently (batch processing).

        Args:
            activities: List of activity dictionaries
            raw_contexts: Mapping of activity_id -> raw_context
            use_cache: Whether to use caching

        Returns:
            List of embedding vectors (same order as input activities)
        """
        if not activities:
            return []

        logger.info(f"Embedding {len(activities)} activities")

        # Build text inputs
        texts = []
        cache_keys = []

        for activity in activities:
            activity_id = activity["id"]
            raw_context = raw_contexts.get(activity_id)
            text = self.build_embedding_input(activity, raw_context)
            texts.append(text)

            if use_cache:
                cache_keys.append(self._get_cache_key(text))

        # Check cache
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []

        if use_cache:
            for i, (text, cache_key) in enumerate(zip(texts, cache_keys)):
                cached = self.cache.get(cache_key)
                if cached is not None:
                    embeddings.append(cached)
                else:
                    embeddings.append(None)  # Placeholder
                    texts_to_embed.append(text)
                    indices_to_embed.append(i)

            logger.debug(f"Cache: {len(activities) - len(texts_to_embed)} hits, {len(texts_to_embed)} misses")
        else:
            texts_to_embed = texts
            indices_to_embed = list(range(len(texts)))
            embeddings = [None] * len(texts)

        # Batch embed cache misses
        if texts_to_embed:
            start_time = time.time()
            new_embeddings = self.model.encode(texts_to_embed, convert_to_numpy=True, show_progress_bar=False)
            elapsed = time.time() - start_time

            logger.info(f"Batch embedded {len(texts_to_embed)} texts in {elapsed:.3f}s ({elapsed/len(texts_to_embed):.3f}s/text)")

            # Fill in results and update cache
            for i, idx in enumerate(indices_to_embed):
                embeddings[idx] = new_embeddings[i]

                if use_cache:
                    self.cache.set(cache_keys[idx], new_embeddings[i])

        return embeddings

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            emb1: First embedding vector
            emb2: Second embedding vector

        Returns:
            Cosine similarity score (0-1)
        """
        from scipy.spatial.distance import cosine
        return float(1 - cosine(emb1, emb2))

    def find_top_k_similar(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: List[np.ndarray],
        k: int = 20
    ) -> List[tuple[int, float]]:
        """
        Find top K most similar embeddings to query.

        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: List of candidate embedding vectors
            k: Number of top results to return

        Returns:
            List of (index, similarity_score) tuples, sorted by score descending
        """
        if not candidate_embeddings:
            return []

        # Compute all similarities
        similarities = []
        for i, cand_emb in enumerate(candidate_embeddings):
            sim = self.cosine_similarity(query_embedding, cand_emb)
            similarities.append((i, sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Return top K
        return similarities[:k]
