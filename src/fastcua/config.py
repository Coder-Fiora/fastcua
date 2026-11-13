"""Runtime configuration. Everything can be overridden via env vars (FASTCUA_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"FASTCUA_{name}", default)


def _envf(name: str, default: float) -> float:
    v = _env(name)
    return float(v) if v else default


def _envb(name: str, default: bool) -> bool:
    v = _env(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes", "on")


@dataclass
class ModelEndpoint:
    """Any OpenAI-compatible /chat/completions endpoint (OpenAI, Gemini, DashScope, vLLM, Ollama, LM Studio...)."""
    base_url: str | None
    api_key: str | None
    model: str | None
    timeout: float = 60.0

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)


@dataclass
class Config:
    # --- L2 planner (cloud, strong reasoning VLM) ---
    planner: ModelEndpoint = field(default_factory=lambda: ModelEndpoint(
        _env("PLANNER_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
        _env("PLANNER_API_KEY", os.environ.get("OPENAI_API_KEY")),
        _env("PLANNER_MODEL"),
    ))
    # --- L1 grounder (local small GUI VLM, e.g. Qwen2.5-VL-3B / UI-TARS via vLLM/Ollama) ---
    grounder: ModelEndpoint = field(default_factory=lambda: ModelEndpoint(
        _env("GROUNDER_BASE_URL"), _env("GROUNDER_API_KEY", "none"), _env("GROUNDER_MODEL"), timeout=15.0,
    ))
    # "abs": pixel coords on the image sent (Qwen2.5-VL); "rel1000": 0..1000 normalized (UI-TARS, Qwen3-VL)
    grounder_coord_mode: str = field(default_factory=lambda: _env("GROUNDER_COORD_MODE", "rel1000"))
    grounder_max_side: int = field(default_factory=lambda: int(_envf("GROUNDER_MAX_SIDE", 1280)))
    planner_max_side: int = field(default_factory=lambda: int(_envf("PLANNER_MAX_SIDE", 1280)))
    # Start the VLM only if AX/OCR have not produced a confident hit within this many ms (hedged request).
    vlm_hedge_ms: float = field(default_factory=lambda: _envf("VLM_HEDGE_MS", 120))

    # --- perception ---
    ocr_languages: tuple[str, ...] = ("zh-Hans", "en-US")
    ocr_accurate: bool = field(default_factory=lambda: _envb("OCR_ACCURATE", False))
    ax_max_nodes: int = 4000
    ax_time_budget_s: float = 0.45

    # --- stability / waiting ---
    change_timeout_s: float = field(default_factory=lambda: _envf("CHANGE_TIMEOUT", 1.0))
    settle_ms: float = field(default_factory=lambda: _envf("SETTLE_MS", 75))
    poll_ms: float = 20
    diff_threshold: float = field(default_factory=lambda: _envf("DIFF_PIXELS", 2))  # changed thumbnail pixels
    max_settle_s: float = field(default_factory=lambda: _envf("MAX_SETTLE", 1.2))
    open_app_max_settle_s: float = field(default_factory=lambda: _envf("OPEN_APP_MAX_SETTLE", 2.0))

    # --- input ---
    click_hold_ms: float = field(default_factory=lambda: _envf("CLICK_HOLD_MS", 12))
    paste_threshold_chars: int = 24  # longer text -> clipboard paste, shorter -> unicode injection
    prefer_ax_actions: bool = field(default_factory=lambda: _envb("PREFER_AX", True))

    # --- safety ---
    failsafe_corner: bool = True
    pause_on_user_input: bool = True
    confirm_dangerous: bool = field(default_factory=lambda: not _envb("YES_DANGEROUS", False))

    # --- agent loop ---
    max_rounds: int = 25
    max_step_retries: int = 1

    home: Path = field(default_factory=lambda: Path(_env("HOME_DIR", str(Path.home() / ".fastcua"))))
    save_screenshots: bool = field(default_factory=lambda: _envb("SAVE_SHOTS", True))

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"
