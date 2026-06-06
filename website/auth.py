"""Discord OAuth2 helpers + Flask plumbing.

Flow:

    /login              -> redirect to Discord's authorize URL
    /auth/callback      -> exchange code, fetch user + guilds, gate on membership
    /logout             -> clear the session

Configuration (env vars, all required):

    DISCORD_CLIENT_ID
    DISCORD_CLIENT_SECRET
    DISCORD_GUILD_ID        # the server they must be a member of
    DISCORD_REDIRECT_URI    # e.g. http://localhost:5000/auth/callback
    FLASK_SECRET_KEY        # any random 32+ char string

Optional:
    DISCORD_GUILD_NAME      # display name on the gate page
"""

from __future__ import annotations

import os
import secrets
from functools import wraps
from typing import Any
from urllib.parse import urlencode

import requests
from flask import (Blueprint, abort, current_app, flash, redirect,
                   render_template, request, session, url_for)


AUTH_URL = "https://discord.com/api/oauth2/authorize"
TOKEN_URL = "https://discord.com/api/oauth2/token"
API_BASE = "https://discord.com/api"
SCOPES = "identify guilds"
HTTP_TIMEOUT = 10  # seconds

bp = Blueprint("auth", __name__)


# ---------- config helpers ----------------------------------------------------


def _env(name: str, *, required: bool = True) -> str:
    value = os.environ.get(name, "").strip()
    if required and not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def config() -> dict[str, str]:
    """Read Discord OAuth config from env. Called per-request so that local
    edits to .env take effect on the next reload."""
    return {
        "client_id": _env("DISCORD_CLIENT_ID"),
        "client_secret": _env("DISCORD_CLIENT_SECRET"),
        "guild_id": _env("DISCORD_GUILD_ID"),
        "redirect_uri": _env("DISCORD_REDIRECT_URI"),
        "guild_name": os.environ.get("DISCORD_GUILD_NAME", "the server"),
    }


# ---------- Discord API -------------------------------------------------------


def _exchange_code(code: str, redirect_uri: str,
                   client_id: str, client_secret: str) -> dict[str, Any]:
    r = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
        },
        auth=(client_id, client_secret),
        headers={"Accept": "application/json"},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def _bearer(access_token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {access_token}"}


def _fetch_me(access_token: str) -> dict[str, Any]:
    r = requests.get(f"{API_BASE}/users/@me",
                     headers=_bearer(access_token), timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()


def _fetch_guilds(access_token: str) -> list[dict[str, Any]]:
    r = requests.get(f"{API_BASE}/users/@me/guilds",
                     headers=_bearer(access_token), timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()


# ---------- session / decorator ----------------------------------------------


def current_user() -> dict[str, Any] | None:
    return session.get("user")


def is_member() -> bool:
    return bool(session.get("is_member"))


def requires_member(view):
    """Routes wrapped with this 401 unless the user is logged in AND a member
    of the configured guild."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not is_member():
            return redirect(url_for("auth.login_page"))
        return view(*args, **kwargs)
    return wrapper


# ---------- routes ------------------------------------------------------------


@bp.route("/login")
def login_page():
    """Public landing page with the Sign in with Discord button."""
    cfg = config()
    return render_template(
        "login.html",
        guild_name=cfg["guild_name"],
        user=current_user(),
    )


@bp.route("/auth/start")
def auth_start():
    """Generate a CSRF-protecting state token and bounce to Discord."""
    cfg = config()
    state = secrets.token_urlsafe(32)
    session["oauth_state"] = state
    qs = urlencode({
        "client_id": cfg["client_id"],
        "redirect_uri": cfg["redirect_uri"],
        "response_type": "code",
        "scope": SCOPES,
        "state": state,
        "prompt": "none",   # skip consent screen on subsequent logins
    })
    return redirect(f"{AUTH_URL}?{qs}")


@bp.route("/auth/callback")
def auth_callback():
    cfg = config()
    error = request.args.get("error")
    if error:
        flash(f"Discord returned an error: {error}", "error")
        return redirect(url_for("auth.login_page"))

    code = request.args.get("code")
    state = request.args.get("state")
    expected = session.pop("oauth_state", None)
    if not code or not state or state != expected:
        abort(400, "Invalid OAuth state. Try logging in again.")

    try:
        token = _exchange_code(
            code=code,
            redirect_uri=cfg["redirect_uri"],
            client_id=cfg["client_id"],
            client_secret=cfg["client_secret"],
        )
        access_token = token["access_token"]
        me = _fetch_me(access_token)
        guilds = _fetch_guilds(access_token)
    except requests.HTTPError as exc:
        current_app.logger.warning("Discord OAuth failed: %s", exc)
        flash("Couldn't reach Discord. Try again in a moment.", "error")
        return redirect(url_for("auth.login_page"))

    member = any(g.get("id") == cfg["guild_id"] for g in guilds)

    session["user"] = {
        "id": me.get("id"),
        "username": me.get("global_name") or me.get("username"),
        "avatar": me.get("avatar"),
        "discriminator": me.get("discriminator"),
    }
    session["is_member"] = member

    if not member:
        return render_template(
            "denied.html",
            user=session["user"],
            guild_name=cfg["guild_name"],
        ), 403

    return redirect(url_for("index"))


@bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login_page"))


# ---------- template helpers --------------------------------------------------


def avatar_url(user: dict[str, Any] | None, size: int = 64) -> str:
    """Build a CDN URL for the user's avatar, or fall back to the default."""
    if not user:
        return ""
    uid = user.get("id")
    avatar = user.get("avatar")
    if uid and avatar:
        ext = "gif" if str(avatar).startswith("a_") else "png"
        return f"https://cdn.discordapp.com/avatars/{uid}/{avatar}.{ext}?size={size}"
    # Default avatar (newer @username style: (id >> 22) % 6)
    try:
        idx = (int(uid) >> 22) % 6 if uid else 0
    except ValueError:
        idx = 0
    return f"https://cdn.discordapp.com/embed/avatars/{idx}.png"
