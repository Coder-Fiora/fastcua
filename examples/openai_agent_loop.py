"""Minimal model-agnostic agent loop using fastcua's Python SDK + any OpenAI-compatible API.

Usage:
    export OPENAI_BASE_URL=http://localhost:11434/v1   # or https://api.openai.com/v1
    export OPENAI_API_KEY=ollama                       # or your API key
    export OPENAI_MODEL=qwen2.5vl:7b                   # any vision + tool-calling model
    uv run python examples/openai_agent_loop.py "Check the active window and tell me what app is open"
"""
from __future__ import annotations

import json
import os
import sys

import httpx

from fastcua import ComputerUseToolkit


def run_loop(goal: str, max_turns: int = 8) -> str:
    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "ollama")
    model = os.environ.get("OPENAI_MODEL", "qwen2.5vl:7b")

    kit = ComputerUseToolkit(allow_shell=False, include_images=True)
    tools = kit.openai_tools(include_run=False)
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a macOS desktop assistant powered by fastcua. "
                "Call fastcua_observe first to inspect the screen, then use fastcua_act as needed. "
                "Stop and answer concisely once the user's goal is complete."
            ),
        },
        {"role": "user", "content": goal},
    ]

    try:
        with httpx.Client(timeout=60.0) as client:
            for _ in range(max_turns):
                resp = client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": messages, "tools": tools},
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return msg.get("content") or ""

                for tc in tool_calls:
                    fn = tc["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments") or "{}"
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    result = kit.execute(name, args)
                    messages.extend(result.to_openai_messages(tool_call_id=tc["id"]))
        return "Reached max_turns without a final response."
    finally:
        kit.close()


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]).strip() or "Observe the current window and summarize what is on screen."
    print(run_loop(task))
