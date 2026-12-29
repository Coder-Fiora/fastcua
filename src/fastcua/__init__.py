"""fastcua — model-agnostic, fast tiered Computer Use engine for macOS."""
from __future__ import annotations

__all__ = [
    "Agent",
    "ComputerUseToolkit",
    "Config",
    "RILStreamParser",
    "RealtimeEngine",
    "Step",
    "ToolResult",
    "hello",
]


def hello() -> str:
    return "Hello from fastcua!"


def __getattr__(name: str):
    if name == "Agent":
        from .agent import Agent
        return Agent
    if name == "Config":
        from .config import Config
        return Config
    if name == "Step":
        from .plan import Step
        return Step
    if name == "RealtimeEngine":
        from .realtime import RealtimeEngine
        return RealtimeEngine
    if name == "RILStreamParser":
        from .ril import RILStreamParser
        return RILStreamParser
    if name in ("ComputerUseToolkit", "ToolResult"):
        from .sdk import ComputerUseToolkit, ToolResult
        return ComputerUseToolkit if name == "ComputerUseToolkit" else ToolResult
    raise AttributeError(f"module 'fastcua' has no attribute {name!r}")
