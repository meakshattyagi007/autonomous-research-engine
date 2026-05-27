"""
app/core/prompts.py

Versioned prompt template loader and renderer.

Prompt files live under ``prompts/`` at the project root.
They are loaded once and cached in memory.

Prompt templates support ``{variable}`` placeholder substitution via
Python's ``str.format_map()``.

Usage::

    from app.core.prompts import PromptRegistry
    registry = PromptRegistry()
    text = registry.render("planner_v1", query="AI in healthcare")
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.logger import get_logger

logger = get_logger(__name__)

# Root of the project (two levels up from this file: app/core/ → app/ → root)
_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


class PromptNotFoundError(FileNotFoundError):
    """Raised when a named prompt file cannot be located."""


class PromptRegistry:
    """
    Loads, caches, and renders versioned prompt templates from disk.

    Files are loaded on first access and stored in memory for the lifetime
    of the process. This ensures no disk I/O during hot request paths.
    """

    def __init__(self, prompts_dir: Path | None = None) -> None:
        self._dir: Path = prompts_dir or _PROMPTS_DIR
        self._cache: dict[str, str] = {}

    def load(self, name: str) -> str:
        """
        Load a prompt template by name (without extension).

        Args:
            name: Prompt file stem, e.g. ``"planner_v1"``.

        Returns:
            Raw prompt template string.

        Raises:
            PromptNotFoundError: If the ``.txt`` file does not exist.
        """
        if name in self._cache:
            return self._cache[name]

        path = self._dir / f"{name}.txt"
        if not path.exists():
            raise PromptNotFoundError(
                f"Prompt '{name}' not found at {path}. "
                f"Available prompts: {self._list_available()}"
            )

        content = path.read_text(encoding="utf-8").strip()
        self._cache[name] = content
        logger.debug("prompt_loaded", name=name, path=str(path), length=len(content))
        return content

    def render(self, name: str, **variables: Any) -> str:
        """
        Load a prompt template and substitute ``{variable}`` placeholders.

        Args:
            name:       Prompt file stem (e.g. ``"researcher_v1"``).
            **variables: Key-value pairs substituted into the template.

        Returns:
            Rendered prompt string ready to send to an LLM.

        Example::

            text = registry.render(
                "planner_v1",
                query="Impact of AI on climate change",
                depth="standard",
            )
        """
        template = self.load(name)
        try:
            rendered = template.format_map(variables)
        except KeyError as exc:
            missing_key = str(exc).strip("'")
            raise ValueError(
                f"Prompt '{name}' requires variable '{missing_key}' "
                f"but it was not provided. Received: {list(variables.keys())}"
            ) from exc

        return rendered

    def _list_available(self) -> list[str]:
        """Return stems of all available prompt files."""
        if not self._dir.exists():
            return []
        return [p.stem for p in self._dir.glob("*.txt")]

    def invalidate_cache(self) -> None:
        """Clear the in-memory cache (useful during testing)."""
        self._cache.clear()


@lru_cache(maxsize=1)
def get_prompt_registry() -> PromptRegistry:
    """Return the application-wide PromptRegistry singleton."""
    return PromptRegistry()
