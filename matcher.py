"""
Core hybrid matching engine: Embeddings + Claude LLM re-ranking.
Implements the two-stage matching pipeline validated by 2025 research.
"""

import json
import logging
from typing import List, Dict, Any, Optional
import anthropic

from config import get_config
from api_client import HomieAPIClient
from embeddings import EmbeddingGenerator
from bm25_retriever import BM25Retriever, reciprocal_rank_fusion


logger = logging.getLogger(__name__)


class MatchResult:
    """Data class for a match result."""

    def __init__(
        self,
        activity_id: str,
        user_id: str,
        user_name: str,
        similarity_score: float,
        match_reason: str,
        match_type: str,
        embedding_score: float
    ):
        self.activity_id = activity_id
        self.user_id = user_id
        self.user_name = user_name
        self.similarity_score = similarity_score
        self.match_reason = match_reason
        self.match_type = match_type
        self.embedding_score = embedding_score

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "activity_id": self.activity_id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "similarity_score": self.similarity_score,
            "match_reason": self.match_reason,
            "match_type": self.match_type,
            "embedding_score": self.embedding_score
        }

    def __repr__(self) -> str:
        return f"Match({self.user_name}, score={self.similarity_score:.2f}, type={self.match_type})"


class HybridMatcher:
    """
    Hybrid matching engine combining:
    1. Fast embedding-based retrieval (Stage 1)
    2. Precise Claude LLM re-ranking (Stage 2)

    Based on 2025 research showing this approach outperforms pure embeddings or pure LLM.
    """

    def __init__(self):
        self.config = get_config()
        self.api_client = HomieAPIClient()
        self.embedding_generator = EmbeddingGenerator()
        self.bm25_retriever = BM25Retriever()

        # Initialize Claude client
        self.claude = anthropic.Anthropic(api_key=self.config.anthropic_api_key)

        logger.info("HybridMatcher initialized")

    def _format_activity_for_llm(
        self,
        activity: Dict[str, Any],
        raw_context: Optional[Dict[str, Any]],
        embedding_score: Optional[float] = None
    ) -> str:
        """Format activity for Claude to understand (concise but complete)."""
        lines = []

        # Header
        activity_id = activity["id"]
        user_info = activity["user_info"]
        lines.append(f"[ID: {activity_id}]")
        lines.append(f"User: {user_info['first_name']} {user_info['last_name']}")

        # Content
        media = activity["media_info"]["display"]["text"]
        lines.append(f"Title: {media['long_title']}")

        if media.get('description'):
            desc = media['description'][:200]
            lines.append(f"Description: {desc}...")

        # Category and source
        lines.append(f"Category: {activity['media_info']['data_source_category']} | Source: {activity['media_info']['data_source_name']}")

        # Metadata
        metadata = activity["media_info"].get("metadata")
        if metadata:
            if metadata.get("creator"):
                lines.append(f"Creator: {metadata['creator']}")
            if metadata.get("tags"):
                tags = ', '.join(metadata['tags'][:5])
                lines.append(f"Tags: {tags}")

        # Raw context summary (KEY!)
        if raw_context and raw_context.get('summary'):
            summary = raw_context['summary'][:300]
            lines.append(f"\nSummary: {summary}...")

        # Engagement
        engagement = activity["engagement_info"]
        status = "Liked" if engagement["is_liked"] else "Not liked"
        lines.append(f"\nEngagement: {engagement['count']} times | {status} | Last: {engagement['last_engaged_at'][:10]}")

        # Embedding score if provided
        if embedding_score is not None:
            lines.append(f"Embedding similarity: {embedding_score:.3f}")

        return "\n".join(lines)

    def _build_reranking_prompt(
        self,
        user_activity: Dict[str, Any],
        user_raw_context: Optional[Dict[str, Any]],
        candidates: List[tuple[Dict[str, Any], float]],
        raw_contexts: Dict[str, Optional[Dict[str, Any]]]
    ) -> str:
        """Build the Claude re-ranking prompt."""

        PROMPT_TEMPLATE = """You are a semantic matching engine for a social AI platform that connects people based on shared interests across multiple apps (DoorDash, TikTok, Spotify, Chess.com, etc.).

USER ACTIVITY:
{user_activity}

CANDIDATE ACTIVITIES (from friends' recent activity):
{candidates}

YOUR TASK:
Re-rank these candidates by true semantic similarity. Consider:

1. SEMANTIC SIMILARITY:
   - Direct: "tacos" ↔ "tacos"
   - Category: "Mexican food order" ↔ "SF food culture videos"
   - Abstract: "chess games" ↔ "strategy content"

2. BEHAVIORAL PATTERNS:
   - Engagement frequency (3x/week = active interest)
   - Preference intensity (liked = strong interest)
   - Recency (active within 24 hours)

3. CROSS-DOMAIN CONNECTIONS:
   - Food orders ↔ food content (TikTok, YouTube)
   - Music listening ↔ artist/concert content
   - Gaming activity ↔ gaming streams

4. CULTURAL/CONTEXTUAL:
   - Location context ("Mission District" ↔ "SF food scene")
   - Temporal patterns (weekend activity)

SCORING GUIDANCE:
- 0.90-1.00: Near-identical interests (same specific topic)
- 0.80-0.89: Strong match (same category, clear connection)
- 0.70-0.79: Good match (related interests, abstract connection)
- 0.60-0.69: Weak match (tangential connection)
- <0.60: Not a match

OUTPUT (valid JSON only, no markdown, no explanation):
{{
  "matches": [
    {{
      "activity_id": "uuid",
      "user_id": "uuid",
      "user_name": "First Last",
      "similarity_score": 0.85,
      "match_reason": "Brief explanation",
      "match_type": "semantic|behavioral|abstract|cross-domain"
    }}
  ]
}}

Rules:
- Only include matches with similarity_score ≥ 0.70
- Return at most 10 matches
- Order by similarity_score descending
- match_reason should be 1 sentence explaining WHY they match
"""

        # Format user activity
        user_formatted = self._format_activity_for_llm(user_activity, user_raw_context)

        # Format candidates
        candidate_lines = []
        for i, (activity, emb_score) in enumerate(candidates, 1):
            raw_ctx = raw_contexts.get(activity["id"])
            candidate_lines.append(f"--- CANDIDATE {i} ---")
            candidate_lines.append(self._format_activity_for_llm(activity, raw_ctx, emb_score))
            candidate_lines.append("")  # Blank line

        candidates_formatted = "\n".join(candidate_lines)

        return PROMPT_TEMPLATE.format(
            user_activity=user_formatted,
            candidates=candidates_formatted
        )

    def _parse_claude_response(self, response_text: str) -> List[Dict[str, Any]]:
        """
        Parse Claude's JSON response, handling various formatting issues.

        Args:
            response_text: Raw text from Claude

        Returns:
            List of match dictionaries

        Raises:
            ValueError: If response cannot be parsed
        """
        # Claude sometimes wraps JSON in markdown code blocks
        text = response_text.strip()

        if "```json" in text:
            # Extract JSON from markdown
            json_str = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            # Extract from generic code block
            json_str = text.split("```")[1].split("```")[0].strip()
        else:
            json_str = text

        try:
            data = json.loads(json_str)
            matches = data.get("matches", [])
            return matches

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Claude response: {e}")
            logger.error(f"Response text: {response_text[:500]}")
            raise ValueError(f"Invalid JSON from Claude: {e}")

    def rerank_with_claude(
        self,
        user_activity: Dict[str, Any],
        user_raw_context: Optional[Dict[str, Any]],
        candidates: List[tuple[Dict[str, Any], float]],
        raw_contexts: Dict[str, Optional[Dict[str, Any]]]
    ) -> List[MatchResult]:
        """
        Use Claude to re-rank top candidates with deep semantic understanding.

        Args:
            user_activity: User's activity
            user_raw_context: User activity's raw context
            candidates: List of (activity, embedding_score) tuples
            raw_contexts: Mapping of activity_id -> raw_context

        Returns:
            List of MatchResult objects
        """
        if not candidates:
            return []

        logger.info(f"Re-ranking {len(candidates)} candidates with Claude")

        # Build prompt
        prompt = self._build_reranking_prompt(
            user_activity,
            user_raw_context,
            candidates,
            raw_contexts
        )

        # Call Claude
        try:
            response = self.claude.messages.create(
                model=self.config.claude_model,
                max_tokens=self.config.claude_max_tokens,
                temperature=self.config.claude_temperature,
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text

            # Parse response
            matches_data = self._parse_claude_response(response_text)

            # Convert to MatchResult objects
            matches = []
            for match_dict in matches_data:
                # Find corresponding activity for embedding score
                embedding_score = 0.0
                for activity, emb_score in candidates:
                    if activity["id"] == match_dict["activity_id"]:
                        embedding_score = emb_score
                        break

                match = MatchResult(
                    activity_id=match_dict["activity_id"],
                    user_id=match_dict["user_id"],
                    user_name=match_dict["user_name"],
                    similarity_score=match_dict["similarity_score"],
                    match_reason=match_dict["match_reason"],
                    match_type=match_dict["match_type"],
                    embedding_score=embedding_score
                )
                matches.append(match)

            logger.info(f"Claude returned {len(matches)} matches")
            return matches

        except Exception as e:
            logger.error(f"Claude re-ranking failed: {e}")
            # Fall back to embedding scores only
            logger.warning("Falling back to embedding-only scores")

            fallback_matches = []
            for activity, emb_score in candidates[:10]:
                if emb_score >= 0.70:
                    match = MatchResult(
                        activity_id=activity["id"],
                        user_id=activity["user_info"]["user_id"],
                        user_name=f"{activity['user_info']['first_name']} {activity['user_info']['last_name']}",
                        similarity_score=emb_score,
                        match_reason="Similar based on content and context",
                        match_type="semantic",
                        embedding_score=emb_score
                    )
                    fallback_matches.append(match)

            return fallback_matches

    def find_matches(
        self,
        user_id: str,
        activity_id: str
    ) -> List[MatchResult]:
        """
        Main matching pipeline: Find matches for a user's activity.

        Two-stage hybrid approach:
        1. Fast embedding retrieval (top 20 candidates)
        2. Precise Claude re-ranking

        Args:
            user_id: User ID
            activity_id: Activity ID to match

        Returns:
            List of MatchResult objects above threshold

        Raises:
            ValueError: If activity not found
        """
        logger.info(f"Finding matches for user={user_id}, activity={activity_id}")

        # 1. Fetch user activity
        user_activity = self.api_client.get_activity_by_id(activity_id)
        if not user_activity:
            raise ValueError(f"Activity {activity_id} not found")

        # 2. Fetch network activities (recent within time window)
        network_activities = self.api_client.get_recent_network_activities(
            days=self.config.temporal_window_days,
            limit=100
        )

        if not network_activities:
            logger.info("No recent network activities found")
            return []

        logger.info(f"Found {len(network_activities)} recent network activities")

        # 3. Fetch raw contexts (batch)
        all_ids = [activity_id] + [a["id"] for a in network_activities]
        raw_contexts = self.api_client.get_raw_contexts(all_ids)

        user_raw_context = raw_contexts.get(activity_id)

        # 4. STAGE 1: Hybrid retrieval (Embeddings + BM25 + RRF)
        if self.config.enable_bm25:
            logger.info("STAGE 1: Hybrid retrieval (Embeddings + BM25 + RRF)")
        else:
            logger.info("STAGE 1: Embedding retrieval (BM25 disabled)")

        # Embed user activity
        user_emb = self.embedding_generator.embed_activities(
            [user_activity],
            {activity_id: user_raw_context}
        )[0]

        # Embed network activities
        network_embs = self.embedding_generator.embed_activities(
            network_activities,
            raw_contexts
        )

        # Get top K by cosine similarity (more candidates for fusion)
        k_semantic = self.config.top_k_semantic if self.config.enable_bm25 else self.config.top_k_candidates
        top_k_indices = self.embedding_generator.find_top_k_similar(
            user_emb,
            network_embs,
            k=k_semantic
        )

        semantic_results = [
            (network_activities[idx], score)
            for idx, score in top_k_indices
        ]

        # BM25 + RRF fusion (if enabled)
        if self.config.enable_bm25:
            try:
                # Build BM25 index
                self.bm25_retriever.build_index(network_activities, raw_contexts)

                # Query BM25
                bm25_results = self.bm25_retriever.search(
                    user_activity,
                    user_raw_context,
                    top_k=self.config.top_k_lexical
                )

                # Apply Reciprocal Rank Fusion
                if bm25_results:
                    rrf_results = reciprocal_rank_fusion(
                        semantic_results=top_k_indices,
                        bm25_results=bm25_results,
                        k=self.config.rrf_k_constant,
                        top_n=self.config.top_k_candidates
                    )

                    # Convert RRF indices back to activities
                    candidates = [
                        (network_activities[idx], score)
                        for idx, score in rrf_results
                    ]

                    logger.info(f"Stage 1 (Hybrid): Fused {len(semantic_results)} semantic + {len(bm25_results)} BM25 → {len(candidates)} candidates")
                else:
                    logger.warning("BM25 returned no results, using semantic-only")
                    candidates = semantic_results[:self.config.top_k_candidates]

            except Exception as e:
                logger.warning(f"Hybrid retrieval failed, falling back to semantic-only: {e}")
                candidates = semantic_results[:self.config.top_k_candidates]
        else:
            # BM25 disabled, use semantic-only
            candidates = semantic_results[:self.config.top_k_candidates]

        if candidates:
            logger.info(f"Stage 1 complete: Top {len(candidates)} candidates, scores {candidates[0][1]:.3f} to {candidates[-1][1]:.3f}")
        else:
            logger.warning("Stage 1 returned no candidates")

        # 5. STAGE 2: Claude re-ranking
        logger.info("STAGE 2: Claude re-ranking")

        matches = self.rerank_with_claude(
            user_activity,
            user_raw_context,
            candidates,
            raw_contexts
        )

        # 6. Filter by threshold
        final_matches = [
            m for m in matches
            if m.similarity_score >= self.config.similarity_threshold
        ]

        logger.info(f"Final: {len(final_matches)} matches above threshold ({self.config.similarity_threshold})")

        return final_matches
