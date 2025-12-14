"""
Configuration management for the hybrid matching system.
Loads environment variables and provides validated configuration.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field, validator


class Config(BaseModel):
    """Application configuration with validation."""

    # API Keys
    anthropic_api_key: str = Field(..., min_length=10)
    phone_number: str = Field(..., pattern=r"^\+?1?\d{10}$")
    homie_api_key: str = Field(..., min_length=30)

    # API Endpoints
    homie_api_base: str = "https://wdf7zt4d64.execute-api.us-east-1.amazonaws.com"

    # Matching Parameters
    embedding_dimension: int = 384  # sentence-transformers/all-MiniLM-L6-v2
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_candidates: int = 20  # Final candidates to Claude (after RRF)
    top_k_semantic: int = 50  # Candidates from embedding retrieval
    top_k_lexical: int = 50  # Candidates from BM25 retrieval
    rrf_k_constant: int = 60  # RRF fusion constant (standard value)
    enable_bm25: bool = True  # Enable hybrid BM25+embeddings retrieval
    similarity_threshold: float = 0.75
    temporal_window_days: int = 7

    # LLM Parameters
    claude_model: str = "claude-sonnet-4-20250514"
    claude_max_tokens: int = 4000
    claude_temperature: float = 0.0  # Deterministic

    # Performance
    embedding_cache_ttl_seconds: int = 300  # 5 minutes
    batch_size: int = 100

    # Logging
    log_level: str = "INFO"

    @validator("phone_number")
    def format_phone_number(cls, v):
        """Ensure phone number is in E.164 format."""
        v = v.strip()
        if not v.startswith('+'):
            if v.startswith('1'):
                v = f'+{v}'
            else:
                v = f'+1{v}'
        return v

    class Config:
        env_file = "..env"
        env_file_encoding = "utf-8"


def load_config() -> Config:
    """
    Load configuration from environment variables.

    Returns:
        Config: Validated configuration object

    Raises:
        ValueError: If required environment variables are missing
    """
    # Load from ..env file
    env_file = Path(__file__).parent / "..env"
    if env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(env_file)

    # Create config from environment
    try:
        config = Config(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            phone_number=os.getenv("PHONE_NUMBER"),
            homie_api_key=os.getenv("HOMIE_API_KEY"),
        )
        return config
    except Exception as e:
        raise ValueError(f"Configuration error: {e}")


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance (singleton pattern)."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
