"""Fast, cached movie poster URL resolution with IMDb CDN fallback."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache


def _head_ok(url: str, timeout: float = 2.5) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 400
    except Exception:
        return False


def _resize_imdb_url(url: str) -> str:
    return re.sub(r"\._V1_.*\.jpg$", "._V1_UX300.jpg", url)


@lru_cache(maxsize=4096)
def resolve_poster_url(
    title: str, year: int | None, tmdb_poster_url: str | None
) -> str | None:
    """Return a working poster URL (TMDB if valid, else IMDb suggestion CDN), or None."""
    if tmdb_poster_url and _head_ok(tmdb_poster_url):
        return tmdb_poster_url

    query_str = f"{title} {year}" if year else title
    encoded = urllib.parse.quote(query_str.strip())
    api_url = f"https://v3.sg.media-imdb.com/suggestion/x/{encoded}.json"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            payload = json.loads(resp.read())
        candidates = [
            d
            for d in payload.get("d", [])
            if isinstance(d, dict) and "i" in d and d.get("qid") in ("movie", "tvMovie", "video", "short", None)
        ]
        if not candidates:
            return None
        if year is not None:
            for cand in candidates:
                if cand.get("y") == year:
                    return _resize_imdb_url(str(cand["i"]["imageUrl"]))
        return _resize_imdb_url(str(candidates[0]["i"]["imageUrl"]))
    except Exception:
        return None


def resolve_posters_batch(
    items: list[tuple[str, int | None, str | None]], max_workers: int = 8
) -> list[str | None]:
    """Resolve poster URLs concurrently for a list of ``(title, year, tmdb_poster_url)``."""
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        return list(pool.map(lambda args: resolve_poster_url(*args), items))
