"""
Reasoning Agent - Planner Module

Orchestrates LLM-driven planning, Genie API execution, adaptive replanning,
and response synthesis with instruction-driven query decomposition.
"""

from .schemas import PlannedQuery, GenieResult, ThinkingStep, FinalAnswer
from .genie_client import GenieClient
from .llm_planner import LLMPlanner
from .reasoning_agent import ReasoningAgent
from .router import RouterClassifier
from .space_registry import SpaceRegistry, GenieSpaceConfig, get_registry

__all__ = [
    "PlannedQuery",
    "GenieResult",
    "ThinkingStep",
    "FinalAnswer",
    "GenieClient",
    "LLMPlanner",
    "ReasoningAgent",
    "RouterClassifier",
    "SpaceRegistry",
    "GenieSpaceConfig",
    "get_registry",
]