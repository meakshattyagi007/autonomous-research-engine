"""
app/tools/scraper.py

Async web page content scraper.

Given a URL, fetches the page HTML and extracts clean readable text using
readability-lxml (Mozilla's Readability algorithm ported to Python).

Features:
    - Async httpx-based fetching with timeout
    - Readability-based main content extraction
    - Graceful fallback to BeautifulSoup paragraph extraction
    - Configurable content length limits
    - Domain-based rate limiting (polite scraping)
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from readability import Document

from app.core.logger import get_logger
from app.core.retry import SEARCH_RETRY_CONFIG, TransientError, async_retry

logger = get_logger(__name__)

# Maximum characters to return per page (avoid overwhelming the LLM context)
_MAX_CONTENT_LENGTH = 8_000

# Minimum delay between requests to the same domain (seconds)
_DOMAIN_RATE_LIMIT_SECONDS = 1.0

# User agent to identify our scraper politely
_USER_AGENT = (
    "Mozilla/5.0 (compatible; ResearchEngineBot/1.0; "
    "+https://research-engine.local/bot)"
)

# HTTP headers for requests
_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}


class ScrapedPage:
    """Result of scraping a single web page."""

    def __init__(
        self,
        url: str,
        title: str,
        content: str,
        word_count: int,
        success: bool = True,
        error: str = "",
    ) -> None:
        self.url = url
        self.title = title
        self.content = content
        self.word_count = word_count
        self.success = success
        self.error = error

    def __bool__(self) -> bool:
        return self.success and len(self.content) > 50


class WebScraper:
    """
    Async web scraper with readability extraction and polite rate limiting.

    Usage::

        scraper = WebScraper()
        page = await scraper.scrape("https://example.com/article")
        print(page.content)
    """

    def __init__(self, max_concurrent: int = 5) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._domain_last_request: dict[str, float] = defaultdict(float)
        self._domain_lock = asyncio.Lock()

    @async_retry(SEARCH_RETRY_CONFIG)
    async def scrape(
        self,
        url: str,
        max_length: int = _MAX_CONTENT_LENGTH,
        timeout: float = 15.0,
    ) -> ScrapedPage:
        """
        Fetch and extract readable content from a URL.

        Args:
            url:        The URL to scrape.
            max_length: Maximum characters of content to return.
            timeout:    HTTP request timeout in seconds.

        Returns:
            ``ScrapedPage`` with extracted content.
        """
        domain = urlparse(url).netloc

        # Polite rate limiting per domain
        await self._rate_limit(domain)

        async with self._semaphore:
            try:
                async with httpx.AsyncClient(
                    headers=_HEADERS,
                    timeout=httpx.Timeout(connect=5.0, read=timeout, write=10.0, pool=5.0),
                    follow_redirects=True,
                    max_redirects=5,
                ) as client:
                    resp = await client.get(url)

                if resp.status_code == 429:
                    raise TransientError(f"Rate limited by {domain} (429)")
                if resp.status_code >= 400:
                    return ScrapedPage(
                        url=url,
                        title="",
                        content="",
                        word_count=0,
                        success=False,
                        error=f"HTTP {resp.status_code}",
                    )

                content_type = resp.headers.get("content-type", "")
                if "html" not in content_type and "text" not in content_type:
                    return ScrapedPage(
                        url=url,
                        title="",
                        content="",
                        word_count=0,
                        success=False,
                        error=f"Non-text content type: {content_type}",
                    )

                html = resp.text

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                logger.warning("scrape_failed", url=url[:80], error=str(exc))
                return ScrapedPage(
                    url=url,
                    title="",
                    content="",
                    word_count=0,
                    success=False,
                    error=str(exc),
                )

        return self._extract_content(url=url, html=html, max_length=max_length)

    async def scrape_many(
        self, urls: list[str], max_length: int = _MAX_CONTENT_LENGTH
    ) -> list[ScrapedPage]:
        """
        Scrape multiple URLs concurrently.

        Args:
            urls:       List of URLs to scrape.
            max_length: Max content length per page.

        Returns:
            List of ``ScrapedPage`` results (including failures).
        """
        tasks = [self.scrape(url, max_length=max_length) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        pages: list[ScrapedPage] = []
        for url, result in zip(urls, results):
            if isinstance(result, Exception):
                logger.warning("scrape_exception", url=url[:80], error=str(result))
                pages.append(
                    ScrapedPage(
                        url=url,
                        title="",
                        content="",
                        word_count=0,
                        success=False,
                        error=str(result),
                    )
                )
            else:
                pages.append(result)

        successful = sum(1 for p in pages if p.success)
        logger.info(
            "scrape_many_completed",
            total=len(urls),
            successful=successful,
            failed=len(urls) - successful,
        )
        return pages

    # ── Private Helpers ───────────────────────────────────────────────────────

    async def _rate_limit(self, domain: str) -> None:
        """Ensure we wait at least ``_DOMAIN_RATE_LIMIT_SECONDS`` between requests to the same domain."""
        async with self._domain_lock:
            now = time.monotonic()
            last = self._domain_last_request[domain]
            gap = now - last
            if gap < _DOMAIN_RATE_LIMIT_SECONDS:
                await asyncio.sleep(_DOMAIN_RATE_LIMIT_SECONDS - gap)
            self._domain_last_request[domain] = time.monotonic()

    @staticmethod
    def _extract_content(url: str, html: str, max_length: int) -> ScrapedPage:
        """
        Extract clean readable text from raw HTML.

        Tries readability-lxml first, falls back to BeautifulSoup.
        """
        title = ""
        content = ""

        # Attempt 1: Mozilla Readability
        try:
            doc = Document(html)
            title = doc.title() or ""
            summary_html = doc.summary()
            soup = BeautifulSoup(summary_html, "lxml")
            content = soup.get_text(separator="\n", strip=True)
        except Exception:
            pass

        # Fallback: BeautifulSoup paragraph extraction
        if not content or len(content) < 100:
            soup = BeautifulSoup(html, "lxml")
            if not title:
                title_tag = soup.find("title")
                title = title_tag.get_text(strip=True) if title_tag else ""

            paragraphs = soup.find_all("p")
            content = "\n".join(p.get_text(strip=True) for p in paragraphs)

        # Clean up whitespace
        content = re.sub(r"\n{3,}", "\n\n", content).strip()

        # Truncate
        if len(content) > max_length:
            content = content[:max_length] + " [content truncated]"

        word_count = len(content.split())

        return ScrapedPage(
            url=url,
            title=title[:200],
            content=content,
            word_count=word_count,
            success=bool(content),
        )
