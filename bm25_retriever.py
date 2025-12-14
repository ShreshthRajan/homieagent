"""
BM25 lexical retrieval module for hybrid search.
Provides keyword-based matching to complement semantic embeddings.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from rank_bm25 import BM25Okapi

from config import get_config


logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25-based lexical retriever for keyword matching.
    Complements semantic embeddings in hybrid search.
    """

    def __init__(self):
        self.config = get_config()
        self.bm25_index = None
        self.corpus_activities = []
        logger.info("BM25Retriever initialized")

    def _extract_keywords(
        self,
        activity: Dict[str, Any],
        raw_context: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Extract keywords from activity for BM25 matching.

        Focus on:
        - Important nouns (creators, locations, entities)
        - Tags
        - Title keywords
        - Category/source names

        Args:
            activity: Activity dictionary
            raw_context: Raw context dictionary

        Returns:
            List of lowercase keyword tokens
        """
        keywords = []

        try:
            # Extract from title (most important)
            media = activity["media_info"]["display"]["text"]
            title = media['long_title']

            # Tokenize: lowercase, split on whitespace and punctuation
            title_tokens = re.findall(r'\b\w+\b', title.lower())
            keywords.extend(title_tokens)

            # Extract from description (if short enough to be specific)
            if media.get('description'):
                desc = media['description'][:200]
                desc_tokens = re.findall(r'\b\w+\b', desc.lower())
                keywords.extend(desc_tokens)

        except KeyError as e:
            logger.warning(f"Missing media info for keyword extraction: {e}")

        # Extract metadata (high-value keywords)
        try:
            # Category and source
            keywords.append(activity['media_info']['data_source_category'].lower())
            keywords.append(activity['media_info']['data_source_name'].lower())

            # Creator name (very important for matching)
            metadata = activity["media_info"].get("metadata")
            if metadata and metadata.get("creator"):
                creator_tokens = re.findall(r'\b\w+\b', metadata['creator'].lower())
                # Weight creator heavily by duplicating
                keywords.extend(creator_tokens * 2)

            # Tags (explicit signals)
            if metadata and metadata.get("tags"):
                for tag in metadata['tags'][:10]:
                    keywords.append(tag.lower())

        except KeyError as e:
            logger.warning(f"Missing metadata for keyword extraction: {e}")

        # Extract key nouns from summary (if available)
        if raw_context and raw_context.get('summary'):
            summary = raw_context['summary'][:300]
            # Extract capitalized words (likely proper nouns)
            proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', summary)
            keywords.extend([noun.lower() for noun in proper_nouns])

        return keywords

    def build_index(
        self,
        activities: List[Dict[str, Any]],
        raw_contexts: Dict[str, Optional[Dict[str, Any]]]
    ):
        """
        Build BM25 index from network activities.

        Args:
            activities: List of network activities
            raw_contexts: Mapping of activity_id -> raw_context
        """
        if not activities:
            logger.warning("No activities to index for BM25")
            return

        logger.info(f"Building BM25 index for {len(activities)} activities")

        # Extract keywords for each activity
        corpus = []
        for activity in activities:
            activity_id = activity["id"]
            raw_context = raw_contexts.get(activity_id)
            keywords = self._extract_keywords(activity, raw_context)
            corpus.append(keywords)

        # Build BM25 index
        self.bm25_index = BM25Okapi(corpus)
        self.corpus_activities = activities

        logger.info(f"BM25 index built with {len(corpus)} documents")

    def search(
        self,
        query_activity: Dict[str, Any],
        query_raw_context: Optional[Dict[str, Any]],
        top_k: int = 50
    ) -> List[Tuple[int, float]]:
        """
        Search BM25 index for matching activities.

        Args:
            query_activity: User's activity to match
            query_raw_context: User activity's raw context
            top_k: Number of top results to return

        Returns:
            List of (index, bm25_score) tuples, sorted by score descending
        """
        if self.bm25_index is None:
            logger.warning("BM25 index not built, returning empty results")
            return []

        # Extract query keywords
        query_keywords = self._extract_keywords(query_activity, query_raw_context)

        if not query_keywords:
            logger.warning("No keywords extracted from query")
            return []

        logger.debug(f"BM25 query keywords: {query_keywords[:10]}")

        # Get BM25 scores
        bm25_scores = self.bm25_index.get_scores(query_keywords)

        # Sort by score descending
        scored_indices = [(i, float(score)) for i, score in enumerate(bm25_scores)]
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        # Return top K
        top_results = scored_indices[:top_k]

        if top_results:
            logger.info(f"BM25 search complete: top {len(top_results)} results, scores {top_results[0][1]:.3f} to {top_results[-1][1]:.3f}")
        else:
            logger.warning("BM25 returned no results")

        return top_results


def reciprocal_rank_fusion(
    semantic_results: List[Tuple[int, float]],
    bm25_results: List[Tuple[int, float]],
    k: int = 60,
    top_n: int = 20
) -> List[Tuple[int, float]]:
    """
    Combine semantic and BM25 results using Reciprocal Rank Fusion.

    RRF is score-agnostic and robust, used in Elasticsearch, OpenSearch, Azure.
    Formula: score = 1/(k + rank_semantic) + 1/(k + rank_bm25)

    Args:
        semantic_results: List of (index, score) from embeddings
        bm25_results: List of (index, score) from BM25
        k: RRF constant (60 is standard, validated in research)
        top_n: Number of top results to return

    Returns:
        List of (index, rrf_score) tuples, sorted by RRF score descending
    """
    # Build rank mappings
    semantic_ranks = {idx: rank for rank, (idx, _) in enumerate(semantic_results, 1)}
    bm25_ranks = {idx: rank for rank, (idx, _) in enumerate(bm25_results, 1)}

    # Get all unique indices
    all_indices = set(semantic_ranks.keys()) | set(bm25_ranks.keys())

    # Compute RRF scores
    rrf_scores = {}
    for idx in all_indices:
        # Get ranks (if not in results, assign a high rank)
        sem_rank = semantic_ranks.get(idx, len(semantic_results) + 100)
        bm25_rank = bm25_ranks.get(idx, len(bm25_results) + 100)

        # RRF formula
        rrf_score = (1.0 / (k + sem_rank)) + (1.0 / (k + bm25_rank))
        rrf_scores[idx] = rrf_score

    # Sort by RRF score descending
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Return top N
    top_results = sorted_results[:top_n]

    logger.info(f"RRF fusion complete: combined {len(semantic_results)} semantic + {len(bm25_results)} BM25 → top {len(top_results)}")

    return top_results
