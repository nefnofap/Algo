"""Delivery: always print to console; optionally POST to a Discord webhook."""
from __future__ import annotations

import requests

import config


def send(text: str) -> None:
    print(text)
    if not config.DISCORD_WEBHOOK_URL:
        return
    # Discord caps messages at 2000 chars; chunk inside code fences.
    chunk = 1900
    for i in range(0, len(text), chunk):
        piece = text[i:i + chunk]
        try:
            requests.post(
                config.DISCORD_WEBHOOK_URL,
                json={"content": f"```\n{piece}\n```"},
                timeout=15,
            )
        except Exception as e:
            print(f"[deliver] Discord post failed: {e}")
            break
