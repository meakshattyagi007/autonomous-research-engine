"""
app/core/config.py

Centralised application configuration using Pydantic Settings.
All values are loaded from environment variables (or .env file).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application-wide configuration settings.

    All fields are populated from environment variables.
    Use ``get_settings()`` (cached) instead of instantiating directly.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = Field(
        default="development", description="Deployment environment"
    )
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    backend_api_url: str | None = Field(
        default=None, description="External/public API URL for client connections (e.g. from dashboard)"
    )
    dashboard_api_url: str | None = Field(
        default=None, description="External/public API URL for the dashboard frontend"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )

    # ── OpenRouter / LLM ─────────────────────────────────────
    openrouter_api_key: str = Field(
        ..., description="OpenRouter API key (required)"
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="OpenRouter API base URL",
    )
    primary_model: str = Field(
        default="google/gemini-2.5-flash",
        description="Primary LLM model identifier on OpenRouter",
    )
    fallback_model: str = Field(
        default="google/gemini-2.0-flash-001",
        description="Fallback model(s) when primary is unavailable (supports comma-separated list for fallback chains)",
    )
    llm_request_timeout_seconds: int = Field(
        default=120, description="Seconds before an LLM request times out"
    )
    llm_max_retries: int = Field(
        default=3, description="Maximum retry attempts for LLM calls"
    )

    # ── Supabase ─────────────────────────────────────────────
    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_service_key: str = Field(
        ..., description="Supabase service-role key (bypass RLS)"
    )

    # ── Orchestration ─────────────────────────────────────────
    max_concurrent_research_tasks: int = Field(
        default=5,
        description="Maximum parallel research agent invocations per workflow",
    )
    max_critic_revision_loops: int = Field(
        default=3, description="Maximum writer-critic revision cycles"
    )

    # ── Optional Integrations ─────────────────────────────────
    serpapi_key: str = Field(
        default="", description="SerpAPI key (optional; falls back to DuckDuckGo)"
    )
    sentry_dsn: str = Field(
        default="", description="Sentry DSN for error tracking (optional)"
    )

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _validate_openrouter_key(cls, v: str) -> str:
        if not v or v.startswith("sk-or-v1-your"):
            raise ValueError(
                "OPENROUTER_API_KEY must be set to a real API key in your .env file."
            )
        return v

    @property
    def is_production(self) -> bool:
        """True when running in production mode."""
        return self.app_env == "production"

    @property
    def api_url(self) -> str:
        """Return the API URL for the dashboard/client connection."""
        if self.backend_api_url:
            return self.backend_api_url
        host = self.app_host
        if host in ("0.0.0.0", "localhost"):
            host = "127.0.0.1"
        return f"http://{host}:{self.app_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application settings singleton.

    Usage::

        from app.core.config import get_settings
        settings = get_settings()
    """
    return Settings()  # type: ignore[call-arg]
