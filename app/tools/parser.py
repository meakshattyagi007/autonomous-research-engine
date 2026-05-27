"""
app/tools/parser.py

Content parsing utilities used by agents to extract structured information
from LLM outputs, scraped web content, and raw text.

Provides:
    - Markdown extraction and section splitting
    - JSON extraction from mixed text/JSON responses
    - Citation URL extraction from markdown
    - Text chunking for long-context handling
    - Confidence scoring heuristics
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


# ── Markdown Parsing ──────────────────────────────────────────────────────────


@dataclass
class MarkdownSection:
    """A single heading + body pair extracted from a markdown document."""

    heading: str
    level: int  # 1 = H1, 2 = H2, etc.
    content: str


def split_markdown_sections(markdown: str) -> list[MarkdownSection]:
    """
    Split a markdown document into its sections by heading.

    Args:
        markdown: Full markdown string.

    Returns:
        List of ``MarkdownSection`` objects in document order.
    """
    sections: list[MarkdownSection] = []
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    matches = list(heading_pattern.finditer(markdown))
    if not matches:
        return [MarkdownSection(heading="Document", level=1, content=markdown.strip())]

    for i, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        content = markdown[start:end].strip()
        sections.append(MarkdownSection(heading=heading, level=level, content=content))

    return sections


def extract_markdown_citations(markdown: str) -> list[str]:
    """
    Extract all URLs from markdown link syntax ``[text](url)``.

    Args:
        markdown: Markdown-formatted text.

    Returns:
        Deduplicated list of URLs found.
    """
    pattern = re.compile(r"\[.*?\]\((https?://[^\)]+)\)")
    return list(dict.fromkeys(pattern.findall(markdown)))


def extract_plain_urls(text: str) -> list[str]:
    """Extract bare URLs from plain text (not markdown links)."""
    pattern = re.compile(r"https?://[^\s\)\]\"\'<>]+")
    return list(dict.fromkeys(pattern.findall(text)))


# ── JSON Extraction ───────────────────────────────────────────────────────────


def extract_json_from_text(text: str) -> Any:
    """
    Attempt to extract and parse the first JSON object or array from text.

    Handles LLM responses that mix prose with JSON blocks.

    Args:
        text: Raw text that may contain JSON.

    Returns:
        Parsed Python object (dict, list, etc.)

    Raises:
        ValueError: If no valid JSON can be extracted.
    """
    # Try parsing the whole string first (fastest path)
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Remove markdown code fences
    fence_pattern = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
    fence_match = fence_pattern.search(stripped)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Find the first { or [ and extract the balanced block
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = stripped.find(start_char)
        if start == -1:
            continue
        depth = 0
        in_string = False
        escape_next = False
        for i, ch in enumerate(stripped[start:], start=start):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
            if not in_string:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        candidate = stripped[start : i + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            break

    raise ValueError(f"No valid JSON found in text: {text[:200]!r}")


# ── Text Chunking ─────────────────────────────────────────────────────────────


def chunk_text(
    text: str,
    chunk_size: int = 2000,
    overlap: int = 200,
) -> list[str]:
    """
    Split long text into overlapping chunks for LLM processing.

    Attempts to split on paragraph boundaries to preserve coherence.

    Args:
        text:       Input text to split.
        chunk_size: Target character count per chunk.
        overlap:    Characters to repeat at the start of the next chunk.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    paragraphs = re.split(r"\n{2,}", text)

    current_chunk = ""
    for para in paragraphs:
        # Split paragraph into sub-paragraphs if it exceeds chunk_size
        sub_paras = []
        if len(para) > chunk_size:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            current_sub = ""
            for sent in sentences:
                if len(current_sub) + len(sent) + 1 > chunk_size and current_sub:
                    sub_paras.append(current_sub.strip())
                    current_sub = sent
                else:
                    current_sub += (" " if current_sub else "") + sent
            if current_sub:
                if len(current_sub) > chunk_size:
                    # If still too large, chunk by character segments
                    for idx in range(0, len(current_sub), chunk_size - overlap):
                        sub_paras.append(current_sub[idx : idx + chunk_size])
                else:
                    sub_paras.append(current_sub.strip())
        else:
            sub_paras = [para]

        for sub_p in sub_paras:
            if len(current_chunk) + len(sub_p) + 2 > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Start next chunk with overlap from the end of the current one
                current_chunk = current_chunk[-overlap:] + "\n\n" + sub_p
            else:
                current_chunk += ("\n\n" if current_chunk else "") + sub_p

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# ── Content Scoring ───────────────────────────────────────────────────────────


def estimate_content_quality(text: str) -> float:
    """
    Heuristically estimate the information quality of scraped text.

    Returns a score between 0.0 and 1.0.

    Scoring considers:
        - Word count (more is generally better, up to a limit)
        - Presence of numeric data (dates, statistics)
        - Presence of citations or URLs
        - Absence of navigation/boilerplate noise
    """
    if not text or len(text) < 50:
        return 0.0

    score = 0.0
    words = text.split()
    word_count = len(words)

    # Word count scoring (sweet spot: 200–2000 words)
    if word_count >= 200:
        score += min(0.3, word_count / 2000 * 0.3)

    # Numeric data presence
    numbers = re.findall(r"\b\d{4}\b|\b\d+%|\$[\d,]+|\b\d+\.\d+\b", text)
    if numbers:
        score += min(0.2, len(numbers) / 20 * 0.2)

    # Sentence length variety (indicates real prose vs nav text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
    if sentence_lengths:
        avg_len = sum(sentence_lengths) / len(sentence_lengths)
        if 8 <= avg_len <= 30:
            score += 0.2

    # URLs and citations
    urls = extract_plain_urls(text)
    if urls:
        score += min(0.15, len(urls) / 10 * 0.15)

    # Avoid boilerplate-heavy pages
    boilerplate_markers = [
        "cookie policy",
        "accept cookies",
        "subscribe to newsletter",
        "javascript is required",
        "enable javascript",
    ]
    lower_text = text.lower()
    if any(marker in lower_text for marker in boilerplate_markers):
        score -= 0.15

    return max(0.0, min(1.0, score))


# ── Formatting ────────────────────────────────────────────────────────────────


def clean_text(text: str) -> str:
    """
    Remove excessive whitespace, normalize unicode, and strip HTML entities.
    """
    # Normalize unicode
    text = text.encode("ascii", "ignore").decode("ascii")

    # Remove HTML entities
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"&#\d+;", " ", text)

    # Collapse whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def truncate_for_llm(text: str, max_chars: int = 6000) -> str:
    """
    Truncate text to fit within an LLM context budget.

    Tries to truncate at a sentence boundary.
    """
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    last_period = max(
        truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?")
    )
    if last_period > max_chars - 500:
        return truncated[: last_period + 1] + " [...]"

    return truncated + " [...]"
