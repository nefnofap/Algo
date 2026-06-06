"""Async multi-agent orchestration layer.

Each agent is a focused async actor communicating over ``asyncio.Queue``s:

    DataAgent --trades--> FeatureAgent --windows--> ToxicityAgent
        --snapshots--> RiskAgent --> MonitoringAgent

All heavy numeric work is delegated to the deterministic
:class:`toxicity.engine.ToxicityEngine`; the agents only handle I/O, buffering,
and back-pressure.
"""

from __future__ import annotations

from toxicity.agents.base import Agent
from toxicity.agents.data_agent import DataAgent
from toxicity.agents.feature_agent import FeatureAgent
from toxicity.agents.monitoring_agent import MonitoringAgent
from toxicity.agents.orchestrator import Orchestrator
from toxicity.agents.risk_agent import RiskAgent
from toxicity.agents.toxicity_agent import ToxicityAgent

__all__ = [
    "Agent",
    "DataAgent",
    "FeatureAgent",
    "ToxicityAgent",
    "RiskAgent",
    "MonitoringAgent",
    "Orchestrator",
]
