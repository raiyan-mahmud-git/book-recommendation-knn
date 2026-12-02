"""Fuzzy book title search using Python's built-in difflib."""

from __future__ import annotations

import difflib
import re

from bookrec.model import BookNotFoundError

_SUBTITLE_SPLIT_RE = re.compile(r"[:(]")


def _score_title(query_cf: str, title: str) -> float:
    title_cf = title.casefold()
    if query_cf == title_cf:
        return 1.0

    # Strong boost when query is a substring (e.g. missing subtitle or edition tag)
    if query_cf in title_cf:
        return 0.85 + 0.15 * (len(query_cf) / max(len(title_cf), 1))

    # Compare against both full title and main title (before ':' or '(')
    main_title_cf = _SUBTITLE_SPLIT_RE.split(title_cf, maxsplit=1)[0].strip()
    full_ratio = difflib.SequenceMatcher(None, query_cf, title_cf).ratio()
    main_ratio = difflib.SequenceMatcher(None, query_cf, main_title_cf).ratio()
    return max(full_ratio, main_ratio * 0.95)


def search_titles(
    query: str,
    titles: list[str],
    limit: int = 5,
) -> list[tuple[str, float]]:
    """Return top-``limit`` matching titles with similarity scores in ``[0, 1]``."""
    query_cf = query.strip().casefold()
    if not query_cf:
        return []

    scored = ((title, _score_title(query_cf, title)) for title in titles)
    ranked = sorted(scored, key=lambda item: (-item[1], len(item[0]), item[0]))
    return ranked[:limit]


def resolve_title(
    query: str,
    titles: list[str],
    cutoff: float = 0.55,
) -> str:
    """Resolve a user query to the best matching catalog title or raise BookNotFoundError."""
    matches = search_titles(query, titles, limit=3)
    if matches and matches[0][1] >= cutoff:
        return matches[0][0]
    suggestions = [title for title, score in matches if score >= 0.35]
    raise BookNotFoundError(query, suggestions=suggestions)
