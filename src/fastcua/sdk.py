"""Model-agnostic Python SDK for plugging fastcua into ANY LLM or agent framework.

Example (any OpenAI-compatible client: Ollama, vLLM, DeepSeek, Qwen, GPT, Gemini...):

    from fastcua import ComputerUseToolkit

    kit = ComputerUseToolkit()
    tools = kit.openai_tools()          # or kit.anthropic_tools() / kit.gemini_tools()
    result = kit.execute("fastcua_observe", {"som": True})
    messages.extend(result.to_openai_messages(tool_call_id="call_1"))
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from .agent import Agent
from .config import Config
from .mcp_server import TOOLS as _MCP_TOOLS, _call_tool


@dataclass(frozen=True)
class ToolResult:
    """Structured result of one fastcua tool call with formatters for major LLM APIs."""

    name: str
    text: str
    is_error: bool = False
    image_jpeg: bytes | None = None

    @property
    def image_base64(self) -> str | None:
        if not self.image_jpeg:
            return None
        return base64.b64encode(self.image_jpeg).decode("ascii")

    def to_mcp_content(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        b64 = self.image_base64
        if b64:
            blocks.append({"type": "image", "data": b64, "mimeType": "image/jpeg"})
        return blocks

    def to_openai_messages(self, tool_call_id: str) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool result message (+ user image message if screenshot attached)."""
        msgs: list[dict[str, Any]] = [{
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": self.name,
            "content": self.text,
        }]
        b64 = self.image_base64
        if b64:
            msgs.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"[Screenshot from {self.name}]"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            })
        return msgs

    def to_anthropic_block(self, tool_use_id: str) -> dict[str, Any]:
        """Return an Anthropic `tool_result` content block (supports inline image natively)."""
        content: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        b64 = self.image_base64
        if b64:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            })
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "is_error": self.is_error,
            "content": content,
        }

    def to_gemini_parts(self) -> list[dict[str, Any]]:
        """Return Gemini-style function_response text + optional inline_data image part."""
        parts: list[dict[str, Any]] = [{"text": self.text}]
        b64 = self.image_base64
        if b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        return parts


class ComputerUseToolkit:
    """Zero-lock-in Computer Use toolkit usable with any LLM or custom agent loop."""

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        allow_shell: bool | None = None,
        include_images: bool = True,
        warmup: bool = False,
        verbose: bool = False,
    ):
        self.cfg = cfg or Config()
        if allow_shell is not None:
            self.cfg.allow_shell = allow_shell
        self.cfg.mcp_inline_image = include_images
        self.agent = Agent(self.cfg, verbose=verbose, warmup=warmup)

    def _raw_tools(self, *, include_run: bool = False) -> list[dict[str, Any]]:
        if include_run:
            return list(_MCP_TOOLS)
        return [t for t in _MCP_TOOLS if t["name"] != "fastcua_run"]

    def openai_tools(self, *, include_run: bool = False) -> list[dict[str, Any]]:
        """OpenAI / Ollama / vLLM / LM Studio / DeepSeek / Qwen tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in self._raw_tools(include_run=include_run)
        ]

    def anthropic_tools(self, *, include_run: bool = False) -> list[dict[str, Any]]:
        """Anthropic Claude `tools` definitions."""
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["inputSchema"],
            }
            for t in self._raw_tools(include_run=include_run)
        ]

    def gemini_tools(self, *, include_run: bool = False) -> list[dict[str, Any]]:
        """Gemini `function_declarations` definitions (works with any Gemini model, no CUA API required)."""
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            }
            for t in self._raw_tools(include_run=include_run)
        ]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Execute a tool call by name and return structured text + optional JPEG screenshot."""
        args = dict(arguments or {})
        if self.cfg.allow_shell and name in ("fastcua_act", "fastcua_run") and "allow_shell" not in args:
            args["allow_shell"] = True
        text, is_err, img_bytes = _call_tool(name, args, self.agent, self.cfg)
        return ToolResult(name=name, text=text, is_error=is_err, image_jpeg=img_bytes)

    def close(self) -> None:
        self.agent.safety.stop()
