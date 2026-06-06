"""Headline pull (free RSS) + optional LLM sentiment.

Without an LLM configured, returns the headlines and a "n/a" bias so the brief
still has a news section. With Ollama configured, asks a local model for a
one-word bias + one-sentence rationale (fully free, runs on your machine).
"""
from __future__ import annotations

import requests

import config

FEEDS = [
    "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
    "https://finance.yahoo.com/news/rssindex",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
]


def headlines(limit: int = 12) -> list[str]:
    try:
        import feedparser
    except Exception:
        return []
    out: list[str] = []
    for url in FEEDS:
        try:
            parsed = feedparser.parse(url)
        except Exception:
            continue
        for e in parsed.entries[:limit]:
            title = getattr(e, "title", "").strip()
            if title:
                out.append(title)
    # de-dup, keep order
    seen, deduped = set(), []
    for h in out:
        if h not in seen:
            seen.add(h)
            deduped.append(h)
    return deduped[:limit]


def news_bias() -> dict:
    heads = headlines()
    if not heads:
        return {"ok": False, "bias": "n/a", "headlines": []}

    if not config.OLLAMA_URL:
        return {"ok": True, "bias": "n/a (no LLM configured)", "headlines": heads}

    prompt = (
        "You are a markets analyst. Given these headlines, respond with the net "
        "market bias as exactly one word (BULLISH, BEARISH, or NEUTRAL), then a "
        "dash and one short sentence explaining why.\n\nHeadlines:\n- "
        + "\n- ".join(heads)
    )
    try:
        r = requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=90,
        )
        r.raise_for_status()
        bias = r.json().get("response", "").strip()
        return {"ok": True, "bias": bias or "n/a", "headlines": heads}
    except Exception as e:
        return {"ok": True, "bias": f"n/a (LLM error: {e})", "headlines": heads}
