"""fastcua — model-agnostic, fast tiered Computer Use engine for macOS."""
from __future__ import annotations

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "Agent",
    "BackgroundSession",
    "CDPLiveSession",
    "ComputerUseToolkit",
    "Config",
    "PidBackend",
    "PidInput",
    "PreviewClient",
    "RILStreamParser",
    "RealtimeEngine",
    "Step",
    "TakeoverResumed",
    "ToolResult",
    "VMBridgeServer",
    "VMClientBackend",
    "hello",
]


def hello() -> str:
    return "Hello from fastcua!"


def __getattr__(name: str):
    if name == "Agent":
        from .agent import Agent
        return Agent
    if name in ("BackgroundSession", "TakeoverResumed"):
        from .session import BackgroundSession, TakeoverResumed
        return BackgroundSession if name == "BackgroundSession" else TakeoverResumed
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
    if name == "CDPLiveSession":
        from .cdp_live import CDPLiveSession
        return CDPLiveSession
    if name in ("PidBackend", "PidInput"):
        from .bg_macos import PidBackend, PidInput
        return PidBackend if name == "PidBackend" else PidInput
    if name in ("VMBridgeServer", "VMClientBackend"):
        from .vm_backend import VMBridgeServer, VMClientBackend
        return VMBridgeServer if name == "VMBridgeServer" else VMClientBackend
    if name == "PreviewClient":
        from .preview import PreviewClient
        return PreviewClient
    if name in ("ComputerUseToolkit", "ToolResult"):
        from .sdk import ComputerUseToolkit, ToolResult
        return ComputerUseToolkit if name == "ComputerUseToolkit" else ToolResult
    raise AttributeError(f"module 'fastcua' has no attribute {name!r}")
