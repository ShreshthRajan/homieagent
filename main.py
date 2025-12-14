#!/usr/bin/env python3
"""
Main entry point for the hybrid matching agent.
Demonstrates the complete matching pipeline.
"""

import sys
import logging
import json
from pathlib import Path
from typing import Optional

from config import get_config
from api_client import HomieAPIClient
from matcher import HybridMatcher


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('matching_agent.log')
    ]
)

logger = logging.getLogger(__name__)


def save_matches_to_file(user_id: str, activity_id: str, matches):
    """Save matches to a JSON file for review."""
    output_dir = Path("matches_output")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / f"matches_{activity_id[:8]}.json"

    data = {
        "user_id": user_id,
        "activity_id": activity_id,
        "match_count": len(matches),
        "matches": [m.to_dict() for m in matches]
    }

    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    logger.info(f"Saved matches to {output_file}")
    return output_file


def display_matches(matches):
    """Display matches in a user-friendly format."""
    if not matches:
        print("\n❌ No matches found above threshold")
        return

    print(f"\n✨ Found {len(matches)} matches!\n")
    print("=" * 80)

    for i, match in enumerate(matches, 1):
        print(f"\n{i}. {match.user_name}")
        print(f"   Score: {match.similarity_score:.2f} (embedding: {match.embedding_score:.2f})")
        print(f"   Type: {match.match_type}")
        print(f"   Reason: {match.match_reason}")
        print(f"   Activity ID: {match.activity_id}")

    print("\n" + "=" * 80)


def run_matching_demo(activity_id: Optional[str] = None):
    """
    Run a demo of the matching system.

    Args:
        activity_id: Optional specific activity ID to match. If None, uses most recent.
    """
    print("=" * 80)
    print("🚀 HOMIE HYBRID MATCHING AGENT")
    print("=" * 80)

    try:
        # Load config
        config = get_config()
        print(f"\n✓ Loaded configuration")
        print(f"  Model: {config.claude_model}")
        print(f"  Threshold: {config.similarity_threshold}")
        print(f"  Temporal window: {config.temporal_window_days} days")

        # Initialize components
        print(f"\n⏳ Initializing matching system...")
        api_client = HomieAPIClient()
        matcher = HybridMatcher()
        print(f"✓ Matching system ready")

        # Get user activity to match
        if activity_id is None:
            print(f"\n📥 Fetching your recent activities...")
            activities = api_client.get_activities(scope="self", limit=5)

            if not activities:
                print("\n❌ No activities found. Please use the app first!")
                return

            # Use most recent activity
            activity = activities[0]
            activity_id = activity["id"]

            print(f"\n🎯 Using your most recent activity:")
            print(f"   Title: {activity['media_info']['display']['text']['short_title']}")
            print(f"   Category: {activity['media_info']['data_source_category']}")
            print(f"   Source: {activity['media_info']['data_source_name']}")
        else:
            print(f"\n🎯 Using activity: {activity_id}")

        # Run matching
        print(f"\n⚡ Running hybrid matching pipeline...")
        print(f"   Stage 1: Embedding retrieval (fast)")
        print(f"   Stage 2: Claude re-ranking (precise)")

        user_id = "self"  # We use authenticated user's data
        matches = matcher.find_matches(user_id, activity_id)

        # Display results
        display_matches(matches)

        # Save to file
        output_file = save_matches_to_file(user_id, activity_id, matches)
        print(f"\n💾 Results saved to: {output_file}")

        # Summary statistics
        if matches:
            avg_score = sum(m.similarity_score for m in matches) / len(matches)
            match_types = {}
            for m in matches:
                match_types[m.match_type] = match_types.get(m.match_type, 0) + 1

            print(f"\n📊 Statistics:")
            print(f"   Average score: {avg_score:.2f}")
            print(f"   Match types: {dict(match_types)}")

        print(f"\n✅ Matching complete!")

    except Exception as e:
        logger.exception("Error during matching")
        print(f"\n❌ Error: {e}")
        sys.exit(1)


def main():
    """Main entry point with CLI argument parsing."""
    import argparse

    parser = argparse.ArgumentParser(description="Homie Hybrid Matching Agent")
    parser.add_argument(
        "--activity-id",
        type=str,
        help="Specific activity ID to match (default: most recent)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    run_matching_demo(args.activity_id)


if __name__ == "__main__":
    main()
