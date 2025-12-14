"""
Homie Internal API client with robust error handling and retry logic.
"""

import time
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import get_config


logger = logging.getLogger(__name__)


class HomieAPIError(Exception):
    """Custom exception for Homie API errors."""
    pass


class HomieAPIClient:
    """
    Client for interacting with the Homie Internal API.
    Handles authentication, retries, and error handling.
    """

    def __init__(self):
        self.config = get_config()
        self.session = self._create_session()
        self.auth_payload = {
            "phone_number": self.config.phone_number,
            "api_key": self.config.homie_api_key
        }

    def _create_session(self) -> requests.Session:
        """Create a requests session with retry logic."""
        session = requests.Session()

        # Configure retries
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)

        return session

    def get_activities(
        self,
        scope: str = "self",
        limit: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        descending: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Fetch activities from the Internal API.

        Args:
            scope: "self" or "network"
            limit: Number of items to fetch (1-100)
            filters: Optional filters (data_source_names, data_source_categories, is_liked)
            descending: Sort order (True = newest first)

        Returns:
            List of activity dictionaries

        Raises:
            HomieAPIError: If API request fails
        """
        url = f"{self.config.homie_api_base}/v1/recsys/internal/histories"

        payload = {
            "auth": self.auth_payload,
            "scope": scope,
            "limit": min(limit, 100),
            "descending": descending
        }

        if filters:
            payload["filters"] = filters

        try:
            logger.debug(f"Fetching activities: scope={scope}, limit={limit}")
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()

            data = response.json()
            activities = data.get("items", [])

            logger.info(f"Fetched {len(activities)} activities (scope={scope})")
            return activities

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise HomieAPIError("Authentication failed - check API key")
            elif e.response.status_code == 404:
                raise HomieAPIError("User not found - check phone number")
            else:
                raise HomieAPIError(f"API error: {e.response.status_code} - {e.response.text}")

        except requests.exceptions.RequestException as e:
            raise HomieAPIError(f"Network error: {e}")

    def get_recent_network_activities(
        self,
        days: int = 7,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Fetch recent network activities within the specified time window.

        Args:
            days: Number of days to look back
            limit: Maximum number of activities to fetch

        Returns:
            List of recent network activities
        """
        activities = self.get_activities(scope="network", limit=limit)

        # Filter by time window
        cutoff = datetime.now() - timedelta(days=days)
        recent = []

        for activity in activities:
            try:
                last_engaged = activity["engagement_info"]["last_engaged_at"]
                # Parse ISO 8601 datetime
                engaged_dt = datetime.fromisoformat(last_engaged.replace('Z', '+00:00'))

                if engaged_dt.replace(tzinfo=None) > cutoff:
                    recent.append(activity)
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping activity with invalid timestamp: {e}")
                continue

        logger.info(f"Filtered to {len(recent)} activities within last {days} days")
        return recent

    def get_raw_contexts(self, block_ids: List[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        """
        Fetch raw contexts for multiple activities (batch).

        Args:
            block_ids: List of activity IDs (max 100)

        Returns:
            Dictionary mapping activity_id -> raw_context (or None if not available)

        Raises:
            HomieAPIError: If API request fails
        """
        if not block_ids:
            return {}

        if len(block_ids) > 100:
            logger.warning(f"Truncating block_ids from {len(block_ids)} to 100")
            block_ids = block_ids[:100]

        url = f"{self.config.homie_api_base}/v1/recsys/internal/histories/raw_context"

        payload = {
            "auth": self.auth_payload,
            "block_ids": block_ids
        }

        try:
            logger.debug(f"Fetching raw contexts for {len(block_ids)} activities")
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()

            data = response.json()
            items = data.get("items", [])

            # Build mapping
            contexts = {}
            for item in items:
                activity_id = item["id"]
                raw_context = item.get("raw_context")
                contexts[activity_id] = raw_context

            logger.info(f"Fetched {len(contexts)} raw contexts, {sum(1 for v in contexts.values() if v)} non-null")
            return contexts

        except requests.exceptions.HTTPError as e:
            raise HomieAPIError(f"API error: {e.response.status_code} - {e.response.text}")
        except requests.exceptions.RequestException as e:
            raise HomieAPIError(f"Network error: {e}")

    def get_activity_by_id(self, activity_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetch a specific activity by ID.
        Note: API doesn't support direct ID lookup, so we fetch recent and filter.

        Args:
            activity_id: Activity UUID

        Returns:
            Activity dictionary or None if not found
        """
        activities = self.get_activities(scope="self", limit=100)

        for activity in activities:
            if activity["id"] == activity_id:
                return activity

        logger.warning(f"Activity {activity_id} not found in recent activities")
        return None
