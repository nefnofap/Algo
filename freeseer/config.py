"""Central configuration for freeseer.

Everything is driven from here so the rest of the code stays clean.
Secrets/keys come from a .env file (see .env.example); none are required
for a first run — the tool degrades gracefully when they are absent.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Secrets / integrations (all optional) ---
FRED_API_KEY        = os.getenv("FRED_API_KEY", "").strip()
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
OLLAMA_URL          = os.getenv("OLLAMA_URL", "").strip()
OLLAMA_MODEL        = os.getenv("OLLAMA_MODEL", "llama3").strip()

# --- What to track ---
# yfinance tickers. Index/vol context symbols use the ^ / Yahoo conventions.
UNDERLYINGS = ["SPY", "QQQ"]      # options analytics run on these
VIX_TICKER  = "^VIX"
DXY_TICKER  = "DX-Y.NYB"

# --- Model parameters ---
RISK_FREE_RATE   = 0.05           # annualized, used for Black-Scholes gamma re-pricing
GEX_DTE_MAX      = 45             # only include options expiring within N days in GEX
GEX_STRIKE_WINDOW = 0.15          # only strikes within +/-15% of spot (trims illiquid wings)
EXP_MOVE_TARGET_DTE = 1           # nearest expiration at least this many days out

# Note: data is ~15 min delayed (free yfinance). Fine for a pre-market brief,
# not suitable for live intraday execution. Swap data.py for a broker feed later.
DATA_DELAYED = True
