"""
app/core/llm.py

Centralised, async LLM client for the research engine.

ALL agent LLM calls MUST go through this module. No agent should
instantiate or call an LLM client directly.

Responsibilities:
    - Async OpenRouter API integration (OpenAI-compatible)
    - Primary → fallback model routing
    - Per-request timeout enforcement
    - Retry logic with exponential backoff (via core.retry)
    - Token usage tracking and telemetry emission
    - Structured JSON response parsing + validation
    - Semaphore-based concurrency limiting

Usage::

    from app.core.llm import LLMClient, get_llm_client

    client = get_llm_client()

    # Free-text response
    response = await client.complete(
        messages=[{"role": "user", "content": "Hello!"}],
        run_id="abc",
        agent="planner",
    )

    # Structured JSON response (validated against a Pydantic model)
    output = await client.complete_structured(
        messages=[...],
        schema=PlannerOutput,
        run_id="abc",
        agent="planner",
    )
"""

from __future__ import annotations

import asyncio
import json
import time
from functools import lru_cache
from typing import Any, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.retry import (
    LLM_RETRY_CONFIG,
    LLMTimeoutError,
    RateLimitError,
    RetryConfig,
    TransientError,
    async_retry,
)
from app.core.schemas import LLMResponse, LLMUsage
from app.core.telemetry import get_telemetry

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

class ModelNotFoundError(Exception):
    """Raised when an LLM model/endpoint is not found or has no active endpoints/providers on OpenRouter."""
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

# Default system instruction injected into every agent call to enforce JSON output
_JSON_SYSTEM_PREFIX = (
    "You are a highly capable AI assistant integrated into a production research engine. "
    "You MUST respond with valid JSON only. "
    "Do NOT include markdown code fences, explanations, or any text outside the JSON object. "
    "Respond with a single JSON object that strictly conforms to the schema provided."
)


class LLMClient:
    """
    Async LLM client that wraps the OpenRouter API.

    Designed to be used as a singleton via ``get_llm_client()``.

    Attributes:
        _semaphore:   Limits concurrent in-flight requests.
        _http_client: Shared async HTTP client with connection pooling.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._settings = settings
        self._base_url = settings.openrouter_base_url.rstrip("/")
        self._api_key = settings.openrouter_api_key
        self._primary_model = settings.primary_model
        self._fallback_model = settings.fallback_model
        self._fallback_models = [m.strip() for m in settings.fallback_model.split(",") if m.strip()]
        if not self._fallback_models:
            self._fallback_models = [settings.fallback_model]
        self._timeout = settings.llm_request_timeout_seconds
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_research_tasks)

        self._http_client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "HTTP-Referer": "https://research-engine.local",
                "X-Title": "Autonomous Research Engine",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(
                connect=10.0,
                read=float(self._timeout),
                write=30.0,
                pool=5.0,
            ),
        )

    async def close(self) -> None:
        """Close the underlying HTTP client. Call during application shutdown."""
        await self._http_client.aclose()

    # ── Core Completion ───────────────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        run_id: str,
        agent: str,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        json_mode: bool = False,
        retry_config: RetryConfig | None = None,
    ) -> LLMResponse:
        """
        Execute an async LLM chat completion request.

        Automatically retries on transient errors with exponential backoff.
        Falls back to the configured fallback model if the primary fails
        after all retries.

        Args:
            messages:     Chat messages in OpenAI format.
            run_id:       Workflow run ID for telemetry correlation.
            agent:        Name of the calling agent (for logging).
            model:        Override model. Defaults to ``primary_model``.
            temperature:  Sampling temperature (0.0 = deterministic).
            max_tokens:   Maximum completion length in tokens.
            json_mode:    If True, instructs the model to return JSON.
            retry_config: Custom retry policy. Defaults to ``LLM_RETRY_CONFIG``.

        Returns:
            ``LLMResponse`` with content, token usage, and latency.

        Raises:
            LLMTimeoutError: If all attempts time out.
            RateLimitError:  If the API consistently rate-limits us.
            TransientError:  For other retryable failures.
        """
        cfg = retry_config or LLM_RETRY_CONFIG
        
        # Determine the sequence of models to try
        initial_model = model or self._primary_model
        chain = [initial_model]
        for fallback in self._fallback_models:
            if fallback not in chain:
                chain.append(fallback)
                
        chain_idx = 0
        attempt = 0
        
        while chain_idx < len(chain):
            current_model = chain[chain_idx]
            attempt += 1
            used_fallback = (current_model != initial_model)
            
            try:
                response = await self._call_api(
                    messages=messages,
                    model=current_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    run_id=run_id,
                    agent=agent,
                )
                # Record successful call in memory telemetry
                await get_telemetry().record_llm_call(
                    run_id=run_id,
                    agent=agent,
                    model=current_model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    latency_ms=response.latency_ms,
                    retries=attempt - 1,
                    used_fallback=used_fallback,
                )
                
                # Persist success log to Supabase
                try:
                    from app.memory.supabase_store import get_store
                    store = get_store()
                    await store.log_event(
                        run_id=run_id,
                        agent=agent,
                        level="INFO",
                        message=f"LLM call successful on model {current_model}",
                        metadata={
                            "model": current_model,
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                            "latency_ms": response.latency_ms,
                            "retries": attempt - 1,
                            "used_fallback": used_fallback,
                        }
                    )
                    await store.increment_run_telemetry(
                        run_id=run_id,
                        tokens_to_add=response.usage.total_tokens,
                        calls_to_add=1,
                    )
                except Exception as store_exc:
                    logger.warning("failed_to_log_llm_call_to_store", run_id=run_id, error=str(store_exc))

                return response

            except ModelNotFoundError as exc:
                # Record model failure in memory telemetry
                await get_telemetry().record_model_failure(
                    run_id=run_id,
                    agent=agent,
                    model=current_model,
                    error=str(exc)
                )

                # Persist model failure to database log event
                try:
                    from app.memory.supabase_store import get_store
                    store = get_store()
                    await store.log_event(
                        run_id=run_id,
                        agent=agent,
                        level="WARNING",
                        message=f"LLM call failed: Model Not Found for {current_model}",
                        metadata={
                            "model": current_model,
                            "error": str(exc),
                            "status_code": exc.status_code or 404,
                            "is_failure": True,
                        }
                    )
                except Exception as store_exc:
                    logger.warning("failed_to_log_model_failure_to_store", run_id=run_id, error=str(store_exc))

                logger.warning(
                    "llm_model_not_found",
                    run_id=run_id,
                    agent=agent,
                    model=current_model,
                    error=str(exc),
                )
                
                # Move to next model in the chain immediately
                if chain_idx + 1 < len(chain):
                    next_model = chain[chain_idx + 1]
                    logger.warning(
                        "switching_to_fallback_model",
                        run_id=run_id,
                        agent=agent,
                        failed_model=current_model,
                        fallback_model=next_model,
                        retry_count=attempt - 1,
                        status_code=exc.status_code or 404,
                    )
                    chain_idx += 1
                    attempt = 0  # Reset attempt counter for next model
                    continue
                else:
                    # No more fallbacks
                    raise
                    
            except (RateLimitError, LLMTimeoutError, TransientError) as exc:
                logger.warning(
                    "llm_attempt_failed",
                    run_id=run_id,
                    agent=agent,
                    model=current_model,
                    attempt=attempt,
                    max_attempts=cfg.max_attempts,
                    error=str(exc),
                )
                
                if attempt >= cfg.max_attempts:
                    # Record model failure in memory telemetry
                    await get_telemetry().record_model_failure(
                        run_id=run_id,
                        agent=agent,
                        model=current_model,
                        error=str(exc)
                    )

                    # Persist model failure to database log event
                    try:
                        from app.memory.supabase_store import get_store
                        store = get_store()
                        status_code = getattr(exc, "status_code", None) or 500
                        await store.log_event(
                            run_id=run_id,
                            agent=agent,
                            level="WARNING",
                            message=f"LLM call failed: Max attempts exhausted for {current_model}",
                            metadata={
                                "model": current_model,
                                "error": str(exc),
                                "status_code": status_code,
                                "is_failure": True,
                            }
                        )
                    except Exception as store_exc:
                        logger.warning("failed_to_log_model_failure_to_store", run_id=run_id, error=str(store_exc))

                    # Try next in chain
                    if chain_idx + 1 < len(chain):
                        next_model = chain[chain_idx + 1]
                        logger.warning(
                            "switching_to_fallback_model",
                            run_id=run_id,
                            agent=agent,
                            failed_model=current_model,
                            fallback_model=next_model,
                            retry_count=attempt,
                            status_code=getattr(exc, "status_code", None) or 500,
                        )
                        chain_idx += 1
                        attempt = 0  # Reset attempt counter for next model
                        continue
                    else:
                        raise
                
                # Exponential backoff before next attempt on the same model
                import random
                base_wait = min(cfg.min_wait * (2 ** (attempt - 1)), cfg.max_wait)
                wait = base_wait + random.uniform(0, cfg.jitter)
                await asyncio.sleep(wait)

        raise TransientError("LLM client exceeded all fallback options and retry attempts without success.")

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[T],
        *,
        run_id: str,
        agent: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        inject_schema_hint: bool = True,
    ) -> T:
        """
        Execute an LLM call and parse the response into a Pydantic model.

        Automatically prepends a JSON enforcement system message and
        injects the target schema definition as context.

        Args:
            messages:            Chat messages (user + optional prior context).
            schema:              Pydantic model class to validate the response.
            run_id:              Workflow run ID.
            agent:               Calling agent name.
            model:               LLM model override.
            temperature:         Sampling temperature.
            max_tokens:          Max completion tokens.
            inject_schema_hint:  Prepend schema description to messages.

        Returns:
            A validated instance of ``schema``.

        Raises:
            ValueError: If the LLM response cannot be parsed or validated.
        """
        augmented_messages = self._build_structured_messages(
            messages=messages,
            schema=schema,
            inject_schema_hint=inject_schema_hint,
        )

        max_parse_attempts = 2
        for parse_attempt in range(1, max_parse_attempts + 1):
            response = await self.complete(
                messages=augmented_messages,
                run_id=run_id,
                agent=agent,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )

            try:
                parsed = self._parse_json_response(response.content, schema)
                return parsed
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                logger.warning(
                    "structured_parse_failed",
                    run_id=run_id,
                    agent=agent,
                    schema=schema.__name__,
                    parse_attempt=parse_attempt,
                    error=str(exc),
                    raw_content=response.content[:500],
                )
                if parse_attempt >= max_parse_attempts:
                    raise ValueError(
                        f"LLM returned invalid JSON for schema {schema.__name__}: {exc}\n"
                        f"Raw response (truncated): {response.content[:1000]}"
                    ) from exc
                # Add a correction message and retry
                augmented_messages = augmented_messages + [
                    {"role": "assistant", "content": response.content},
                    {
                        "role": "user",
                        "content": (
                            f"Your response was invalid JSON or did not match the schema. "
                            f"Error: {exc}. "
                            f"Please respond with ONLY a valid JSON object conforming exactly "
                            f"to the {schema.__name__} schema. No extra text."
                        ),
                    },
                ]

        raise ValueError("Structured completion failed after all parse attempts.")

    # ── Internal Helpers ──────────────────────────────────────────────────────

    async def _call_api(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        run_id: str,
        agent: str,
    ) -> LLMResponse:
        """
        Low-level HTTP call to the OpenRouter completions endpoint.

        Maps HTTP errors to typed exceptions understood by the retry layer.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        start_time = time.perf_counter()

        async with self._semaphore:
            try:
                resp = await self._http_client.post(
                    "/chat/completions",
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"LLM request timed out after {self._timeout}s: {exc}"
                ) from exc
            except httpx.NetworkError as exc:
                raise TransientError(f"Network error calling LLM: {exc}") from exc

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Try to parse error JSON if present
        error_msg = ""
        error_code = None
        try:
            err_json = resp.json()
            if "error" in err_json and isinstance(err_json["error"], dict):
                error_msg = err_json["error"].get("message", "")
                error_code = err_json["error"].get("code")
        except Exception:
            pass

        # Map HTTP status codes to typed exceptions
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After", "unknown")
            raise RateLimitError(
                f"OpenRouter rate limit hit (429). Retry-After: {retry_after}"
            )
        if resp.status_code in (500, 502, 503, 504):
            raise TransientError(
                f"OpenRouter server error {resp.status_code}: {resp.text[:200]}"
            )
        if resp.status_code == 401:
            raise PermissionError(
                "Invalid OPENROUTER_API_KEY. Check your .env configuration."
            )
        if resp.status_code == 404 or error_code == 404 or "No endpoints found" in error_msg or "model not found" in error_msg.lower():
            raise ModelNotFoundError(
                f"Model endpoint {model} not found or has no active endpoints on OpenRouter (HTTP {resp.status_code}): {error_msg or resp.text[:300]}",
                status_code=resp.status_code
            )
        if resp.status_code != 200:
            raise TransientError(
                f"Unexpected HTTP {resp.status_code} from OpenRouter: {resp.text[:300]}"
            )

        data = resp.json()

        # Extract content from response
        try:
            content: str = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise TransientError(
                f"Malformed OpenRouter response — could not extract content: {data}"
            ) from exc

        # Extract usage metadata
        usage_data = data.get("usage", {})
        usage = LLMUsage(
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            completion_tokens=usage_data.get("completion_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

        return LLMResponse(
            content=content,
            model_used=data.get("model", model),
            usage=usage,
            latency_ms=latency_ms,
        )

    def _build_structured_messages(
        self,
        messages: list[dict[str, str]],
        schema: Type[T],
        inject_schema_hint: bool,
    ) -> list[dict[str, str]]:
        """
        Prepend a JSON enforcement system message and optionally inject the
        schema definition to help the model produce correct output.
        """
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system_content = (
            f"{_JSON_SYSTEM_PREFIX}\n\n"
            f"Target JSON Schema ({schema.__name__}):\n```json\n{schema_json}\n```"
            if inject_schema_hint
            else _JSON_SYSTEM_PREFIX
        )

        # If there's already a system message, prepend to it; otherwise inject one
        if messages and messages[0]["role"] == "system":
            augmented = [
                {
                    "role": "system",
                    "content": system_content + "\n\n" + messages[0]["content"],
                }
            ] + messages[1:]
        else:
            augmented = [{"role": "system", "content": system_content}] + messages

        return augmented

    @staticmethod
    def _parse_json_response(content: str, schema: Type[T]) -> T:
        """
        Extract and validate a JSON object from an LLM response string.

        Handles common LLM quirks:
            - Markdown code fences (```json ... ```)
            - Leading/trailing whitespace
            - BOM characters
        """
        # Strip BOM and whitespace
        content = content.strip().lstrip("\ufeff")

        # Strip markdown code fences
        if content.startswith("```"):
            lines = content.splitlines()
            # Remove first line (```json or ```) and last line (```)
            inner = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            content = inner.strip()

        # Find the first { or [ to handle any preamble text
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start_idx = content.find(start_char)
            if start_idx != -1:
                # Find matching end
                depth = 0
                end_idx = -1
                for i, ch in enumerate(content[start_idx:], start=start_idx):
                    if ch == start_char:
                        depth += 1
                    elif ch == end_char:
                        depth -= 1
                        if depth == 0:
                            end_idx = i + 1
                            break
                if end_idx != -1:
                    content = content[start_idx:end_idx]
                    break

        data = json.loads(content)
        return schema.model_validate(data)


# ── Singleton ─────────────────────────────────────────────────────────────────

_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """
    Return the application-wide LLMClient singleton.

    Initialize once; reuse across all agents.
    """
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


async def shutdown_llm_client() -> None:
    """Gracefully close the LLM client HTTP connection pool."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
