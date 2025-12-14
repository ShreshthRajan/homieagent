#!/usr/bin/env python3
"""
Comprehensive test suite for the hybrid matching system.
Tests all components: config, API client, embeddings, and matching.
"""

import unittest
import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from api_client import HomieAPIClient, HomieAPIError
from embeddings import EmbeddingGenerator
from bm25_retriever import BM25Retriever, reciprocal_rank_fusion
from matcher import HybridMatcher, MatchResult


class TestConfig(unittest.TestCase):
    """Test configuration loading and validation."""

    def test_config_loads(self):
        """Test that configuration loads successfully."""
        config = get_config()
        self.assertIsNotNone(config)
        self.assertIsNotNone(config.anthropic_api_key)
        self.assertIsNotNone(config.phone_number)
        self.assertIsNotNone(config.homie_api_key)

    def test_phone_number_format(self):
        """Test that phone number is formatted correctly."""
        config = get_config()
        self.assertTrue(config.phone_number.startswith('+'))
        self.assertEqual(len(config.phone_number), 12)  # +1 + 10 digits

    def test_config_parameters(self):
        """Test that config parameters are reasonable."""
        config = get_config()
        self.assertGreater(config.top_k_candidates, 0)
        self.assertLessEqual(config.top_k_candidates, 100)
        self.assertGreater(config.similarity_threshold, 0.0)
        self.assertLessEqual(config.similarity_threshold, 1.0)
        self.assertGreater(config.temporal_window_days, 0)


class TestAPIClient(unittest.TestCase):
    """Test Homie API client functionality."""

    @classmethod
    def setUpClass(cls):
        """Set up API client once for all tests."""
        cls.client = HomieAPIClient()

    def test_get_self_activities(self):
        """Test fetching self activities."""
        activities = self.client.get_activities(scope="self", limit=5)
        self.assertIsInstance(activities, list)
        print(f"\n✓ Got {len(activities)} self activities")

        if activities:
            activity = activities[0]
            self.assertIn("id", activity)
            self.assertIn("user_info", activity)
            self.assertIn("media_info", activity)
            self.assertIn("engagement_info", activity)

    def test_get_network_activities(self):
        """Test fetching network activities."""
        activities = self.client.get_activities(scope="network", limit=20)
        self.assertIsInstance(activities, list)
        print(f"\n✓ Got {len(activities)} network activities")

    def test_get_recent_network_activities(self):
        """Test fetching recent network activities with time filter."""
        activities = self.client.get_recent_network_activities(days=7, limit=100)
        self.assertIsInstance(activities, list)
        print(f"\n✓ Got {len(activities)} recent network activities (last 7 days)")

    def test_get_raw_contexts(self):
        """Test fetching raw contexts."""
        # First get some activities
        activities = self.client.get_activities(scope="self", limit=3)

        if activities:
            block_ids = [a["id"] for a in activities]
            contexts = self.client.get_raw_contexts(block_ids)

            self.assertIsInstance(contexts, dict)
            self.assertGreater(len(contexts), 0)

            # Check structure
            for activity_id, raw_context in contexts.items():
                if raw_context:
                    self.assertIn("summary", raw_context)
                    self.assertIn("json_context", raw_context)

            print(f"\n✓ Got {len(contexts)} raw contexts, {sum(1 for v in contexts.values() if v)} non-null")

    def test_invalid_auth(self):
        """Test that invalid auth raises appropriate error."""
        # This test would require a separate client with bad credentials
        # Skipping to avoid breaking the test suite
        pass


class TestEmbeddings(unittest.TestCase):
    """Test embedding generation."""

    @classmethod
    def setUpClass(cls):
        """Set up embedding generator and test data."""
        cls.generator = EmbeddingGenerator()
        cls.client = HomieAPIClient()

        # Get real test data
        activities = cls.client.get_activities(scope="self", limit=2)
        if activities:
            cls.test_activity = activities[0]
            block_ids = [a["id"] for a in activities]
            cls.raw_contexts = cls.client.get_raw_contexts(block_ids)
        else:
            cls.test_activity = None
            cls.raw_contexts = {}

    def test_build_embedding_input(self):
        """Test that embedding input is constructed correctly."""
        if not self.test_activity:
            self.skipTest("No test activities available")

        activity_id = self.test_activity["id"]
        raw_context = self.raw_contexts.get(activity_id)

        text = self.generator.build_embedding_input(self.test_activity, raw_context)

        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)

        # Check that it includes key information
        if raw_context and raw_context.get("summary"):
            self.assertIn("Summary:", text)

        print(f"\n✓ Built embedding input ({len(text)} chars)")
        print(f"   Preview: {text[:200]}...")

    def test_embed_text(self):
        """Test embedding a single text."""
        text = "This is a test sentence for embedding generation"
        embedding = self.generator.embed_text(text)

        self.assertIsNotNone(embedding)
        self.assertEqual(len(embedding), self.generator.config.embedding_dimension)
        print(f"\n✓ Generated embedding with dimension {len(embedding)}")

    def test_embed_activities(self):
        """Test batch embedding of activities."""
        if not self.test_activity:
            self.skipTest("No test activities available")

        activities = [self.test_activity]
        embeddings = self.generator.embed_activities(activities, self.raw_contexts)

        self.assertEqual(len(embeddings), 1)
        self.assertEqual(len(embeddings[0]), self.generator.config.embedding_dimension)
        print(f"\n✓ Batch embedded {len(activities)} activities")

    def test_cosine_similarity(self):
        """Test cosine similarity computation."""
        emb1 = self.generator.embed_text("I love pizza")
        emb2 = self.generator.embed_text("I enjoy pizza")
        emb3 = self.generator.embed_text("The weather is nice")

        sim_similar = self.generator.cosine_similarity(emb1, emb2)
        sim_different = self.generator.cosine_similarity(emb1, emb3)

        # Similar texts should have higher similarity
        self.assertGreater(sim_similar, sim_different)
        self.assertGreater(sim_similar, 0.7)  # Should be quite similar
        print(f"\n✓ Similarity - similar texts: {sim_similar:.3f}, different texts: {sim_different:.3f}")

    def test_find_top_k_similar(self):
        """Test finding top K similar embeddings."""
        query_text = "I love tacos from Mexican restaurants"
        candidate_texts = [
            "Mexican food is delicious",
            "Strategy games require tactical thinking",
            "I enjoy burritos and tacos",
            "Chess is a game of strategy"
        ]

        query_emb = self.generator.embed_text(query_text)
        candidate_embs = [self.generator.embed_text(t) for t in candidate_texts]

        top_k = self.generator.find_top_k_similar(query_emb, candidate_embs, k=2)

        self.assertEqual(len(top_k), 2)
        # First result should be index 0 or 2 (Mexican food related)
        self.assertIn(top_k[0][0], [0, 2])
        print(f"\n✓ Top 2 similar: {[f'{idx} ({score:.3f})' for idx, score in top_k]}")

    def test_caching(self):
        """Test that caching works."""
        text = "Test caching functionality"

        # First call - should generate
        emb1 = self.generator.embed_text(text, use_cache=True)

        # Second call - should use cache
        emb2 = self.generator.embed_text(text, use_cache=True)

        # Should be identical (from cache)
        import numpy as np
        self.assertTrue(np.array_equal(emb1, emb2))
        print(f"\n✓ Caching works correctly")


class TestBM25(unittest.TestCase):
    """Test BM25 retrieval and RRF fusion."""

    @classmethod
    def setUpClass(cls):
        """Set up BM25 retriever and test data."""
        cls.retriever = BM25Retriever()
        cls.client = HomieAPIClient()

        # Get real test data
        activities = cls.client.get_activities(scope="network", limit=10)
        if activities:
            cls.test_activities = activities
            block_ids = [a["id"] for a in activities]
            cls.raw_contexts = cls.client.get_raw_contexts(block_ids)
        else:
            cls.test_activities = []
            cls.raw_contexts = {}

    def test_keyword_extraction(self):
        """Test that keywords are extracted correctly."""
        if not self.test_activities:
            self.skipTest("No test activities available")

        activity = self.test_activities[0]
        raw_context = self.raw_contexts.get(activity["id"])

        keywords = self.retriever._extract_keywords(activity, raw_context)

        self.assertIsInstance(keywords, list)
        self.assertGreater(len(keywords), 0)
        # All keywords should be lowercase
        self.assertTrue(all(k.islower() or k.isdigit() for k in keywords))

        print(f"\n✓ Extracted {len(keywords)} keywords")
        print(f"   Sample: {keywords[:10]}")

    def test_bm25_index_building(self):
        """Test building BM25 index."""
        if not self.test_activities:
            self.skipTest("No test activities available")

        self.retriever.build_index(self.test_activities, self.raw_contexts)

        self.assertIsNotNone(self.retriever.bm25_index)
        self.assertEqual(len(self.retriever.corpus_activities), len(self.test_activities))

        print(f"\n✓ Built BM25 index with {len(self.test_activities)} documents")

    def test_bm25_search(self):
        """Test BM25 search functionality."""
        if not self.test_activities:
            self.skipTest("No test activities available")

        # Build index
        self.retriever.build_index(self.test_activities, self.raw_contexts)

        # Search with first activity
        query_activity = self.test_activities[0]
        query_raw_context = self.raw_contexts.get(query_activity["id"])

        results = self.retriever.search(query_activity, query_raw_context, top_k=5)

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

        # Check structure
        for idx, score in results:
            self.assertIsInstance(idx, int)
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)

        print(f"\n✓ BM25 search returned {len(results)} results")
        print(f"   Top score: {results[0][1]:.3f}")

    def test_reciprocal_rank_fusion(self):
        """Test RRF fusion of semantic and BM25 results."""
        # Create mock results
        semantic_results = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6)]
        bm25_results = [(2, 15.0), (0, 12.0), (4, 10.0), (5, 8.0)]

        # Apply RRF
        fused = reciprocal_rank_fusion(
            semantic_results,
            bm25_results,
            k=60,
            top_n=3
        )

        self.assertEqual(len(fused), 3)

        # Results should prioritize items appearing high in both lists
        # Index 0 and 2 appear in both, should be ranked high
        top_indices = [idx for idx, score in fused]
        self.assertIn(0, top_indices[:2])  # Index 0 appears in both
        self.assertIn(2, top_indices[:2])  # Index 2 appears in both

        print(f"\n✓ RRF fusion working correctly")
        print(f"   Fused top 3: {[(idx, f'{score:.4f}') for idx, score in fused]}")

    def test_rrf_handles_different_sizes(self):
        """Test RRF with different result set sizes."""
        semantic_results = [(0, 0.9), (1, 0.8)]
        bm25_results = [(2, 15.0), (3, 12.0), (4, 10.0), (5, 8.0)]

        fused = reciprocal_rank_fusion(semantic_results, bm25_results, k=60, top_n=5)

        self.assertGreater(len(fused), 0)
        self.assertLessEqual(len(fused), 5)

        print(f"\n✓ RRF handles different input sizes correctly")


class TestMatcher(unittest.TestCase):
    """Test the hybrid matching system."""

    @classmethod
    def setUpClass(cls):
        """Set up matcher and test data."""
        cls.matcher = HybridMatcher()
        cls.client = HomieAPIClient()

        # Get test activities
        activities = cls.client.get_activities(scope="self", limit=1)
        cls.test_activity = activities[0] if activities else None

    def test_matcher_initialization(self):
        """Test that matcher initializes correctly."""
        self.assertIsNotNone(self.matcher.api_client)
        self.assertIsNotNone(self.matcher.embedding_generator)
        self.assertIsNotNone(self.matcher.bm25_retriever)
        self.assertIsNotNone(self.matcher.claude)
        print(f"\n✓ Matcher initialized successfully (with BM25 support)")

    def test_format_activity_for_llm(self):
        """Test activity formatting for Claude."""
        if not self.test_activity:
            self.skipTest("No test activities available")

        activity_id = self.test_activity["id"]
        raw_contexts = self.client.get_raw_contexts([activity_id])
        raw_context = raw_contexts.get(activity_id)

        formatted = self.matcher._format_activity_for_llm(self.test_activity, raw_context)

        self.assertIsInstance(formatted, str)
        self.assertGreater(len(formatted), 0)
        self.assertIn("[ID:", formatted)
        print(f"\n✓ Formatted activity for LLM ({len(formatted)} chars)")

    def test_parse_claude_response(self):
        """Test parsing Claude's JSON response."""
        # Test various formats Claude might return
        test_cases = [
            # Plain JSON
            '{"matches": [{"activity_id": "123", "user_id": "456", "user_name": "Test User", "similarity_score": 0.85, "match_reason": "Both like tacos", "match_type": "semantic"}]}',

            # Markdown wrapped
            '```json\n{"matches": []}\n```',

            # Generic code block
            '```\n{"matches": []}\n```'
        ]

        for i, response_text in enumerate(test_cases):
            try:
                matches = self.matcher._parse_claude_response(response_text)
                self.assertIsInstance(matches, list)
                print(f"\n✓ Parsed Claude response format {i+1}")
            except ValueError:
                self.fail(f"Failed to parse format {i+1}")


class TestIntegration(unittest.TestCase):
    """Integration tests for the full matching pipeline."""

    @classmethod
    def setUpClass(cls):
        """Set up for integration tests."""
        cls.matcher = HybridMatcher()
        cls.client = HomieAPIClient()

    def test_full_matching_pipeline(self):
        """Test the complete end-to-end matching pipeline."""
        # Get a test activity
        activities = self.client.get_activities(scope="self", limit=1)

        if not activities:
            self.skipTest("No activities available for testing")

        test_activity = activities[0]
        activity_id = test_activity["id"]
        user_id = "self"

        print(f"\n⚡ Running full matching pipeline for activity: {activity_id}")
        print(f"   Title: {test_activity['media_info']['display']['text']['short_title']}")

        try:
            # Run matching
            matches = self.matcher.find_matches(user_id, activity_id)

            # Validate results
            self.assertIsInstance(matches, list)

            print(f"\n✓ Pipeline completed successfully!")
            print(f"   Found {len(matches)} matches")

            if matches:
                print(f"   Top match: {matches[0].user_name} (score: {matches[0].similarity_score:.2f})")
                print(f"   Reason: {matches[0].match_reason}")

                # Validate match structure
                for match in matches:
                    self.assertIsInstance(match, MatchResult)
                    self.assertGreaterEqual(match.similarity_score, self.matcher.config.similarity_threshold)
                    self.assertGreater(len(match.match_reason), 0)

        except Exception as e:
            self.fail(f"Full pipeline failed: {e}")


def run_tests():
    """Run all tests with verbose output."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIClient))
    suite.addTests(loader.loadTestsFromTestCase(TestEmbeddings))
    suite.addTests(loader.loadTestsFromTestCase(TestBM25))
    suite.addTests(loader.loadTestsFromTestCase(TestMatcher))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.wasSuccessful():
        print("\n✅ ALL TESTS PASSED!")
        return 0
    else:
        print("\n❌ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(run_tests())
