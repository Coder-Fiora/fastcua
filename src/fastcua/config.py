"""Runtime configuration. Everything can be overridden via env vars (FASTCUA_*)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"FASTCUA_{name}", default)


def _envf(name: str, default: float) -> float:
    v = _env(name)
    if not v or not v.strip():
        return default
    try:
        val = float(v)
    except ValueError:
        return default
    return val if math.isfinite(val) else default


def _envi(name: str, default: int) -> int:
    v = _env(name)
    if not v or not v.strip():
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _envb(name: str, default: bool) -> bool:
    v = _env(name)
    if v is None or not v.strip():
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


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
    grounder_coord_mode: str = field(default_factory=lambda: _env("GROUNDER_COORD_MODE", "auto"))
    grounder_family: str = field(default_factory=lambda: _env("GROUNDER_FAMILY", "auto"))
    grounder_max_side: int = field(default_factory=lambda: int(_envf("GROUNDER_MAX_SIDE", 1280)))
    planner_max_side: int = field(default_factory=lambda: int(_envf("PLANNER_MAX_SIDE", 1280)))
    # Start the VLM only if AX/OCR have not produced a confident hit within this many ms (hedged request).
    vlm_hedge_ms: float = field(default_factory=lambda: _envf("VLM_HEDGE_MS", 120))
    vlm_cjk_hedge_ms: float = field(default_factory=lambda: _envf("VLM_CJK_HEDGE_MS", 600))
    vlm_zoom_crop: bool = field(default_factory=lambda: _envb("VLM_ZOOM_CROP", True))
    lazy_screenshots: bool = field(default_factory=lambda: _envb("LAZY_SHOTS", True))
    ax_lead_ms: float = field(default_factory=lambda: _envf("AX_LEAD_MS", 25))
    use_native: bool = field(default_factory=lambda: not _envb("NO_NATIVE", False))
    use_sck: bool = field(default_factory=lambda: _envb("USE_SCK", True))
    planner_text_first: bool = field(default_factory=lambda: _envb("TEXT_FIRST", True))
    daemon_perc_ttl_s: float = field(default_factory=lambda: _envf("PERC_TTL", 2.5))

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
    planner_mode: str = field(default_factory=lambda: (_env("PLANNER_MODE", "auto") or "auto").strip().lower())
    max_vision_turns: int = field(default_factory=lambda: max(1, _envi("MAX_VISION_TURNS", 2)))
    auto_script: bool = field(default_factory=lambda: _envb("AUTO_SCRIPT", True))
    allow_shell: bool = field(default_factory=lambda: _envb("ALLOW_SHELL", False))
    mcp_inline_image: bool = field(default_factory=lambda: _envb("MCP_INLINE_IMAGE", True))
    max_rounds: int = field(default_factory=lambda: _envi("MAX_ROUNDS", 25))
    max_step_retries: int = field(default_factory=lambda: _envi("MAX_STEP_RETRIES", 1))

    # --- pure-vision high-frequency realtime loop (Canvas / games / Aim Trainer / unfamiliar UI) ---
    realtime_max_side: int = field(default_factory=lambda: int(_envf("REALTIME_MAX_SIDE", 1024)))
    realtime_jpeg_quality: int = field(default_factory=lambda: max(30, min(95, _envi("REALTIME_JPEG_QUALITY", 72))))
    realtime_history_side: int = field(default_factory=lambda: int(_envf("REALTIME_HISTORY_SIDE", 320)))
    realtime_vision_turns: int = field(default_factory=lambda: max(1, _envi("REALTIME_VISION_TURNS", 2)))
    realtime_history_turns: int = field(default_factory=lambda: max(0, _envi("REALTIME_HISTORY_TURNS", 2)))
    realtime_coord_mode: str = field(default_factory=lambda: (_env("REALTIME_COORD_MODE", "rel1000") or "rel1000").strip().lower())
    realtime_click_hold_ms: float = field(default_factory=lambda: _envf("REALTIME_CLICK_HOLD_MS", 6.0))
    realtime_max_turns: int = field(default_factory=lambda: max(1, _envi("REALTIME_MAX_TURNS", 60)))
    realtime_max_tokens: int = field(default_factory=lambda: max(16, _envi("REALTIME_MAX_TOKENS", 96)))
    realtime_wait_change_ms: float = field(default_factory=lambda: max(0.0, _envf("REALTIME_WAIT_CHANGE_MS", 0.0)))
    realtime_min_interval_ms: float = field(default_factory=lambda: max(0.0, _envf("REALTIME_MIN_INTERVAL_MS", 0.0)))
    realtime_backend: str = field(default_factory=lambda: (_env("REALTIME_BACKEND", "auto") or "auto").strip().lower())
    # None resolves the local caller. Daemon requests supply a PID or 0.
    preview_owner_pid: int | None = None
    preview_fps: int = field(default_factory=lambda: max(1, min(30, _envi("PREVIEW_FPS", 30))))
    realtime_preview: bool = field(default_factory=lambda: _envb("REALTIME_PREVIEW", True))
    cdp_default_url: str = field(default_factory=lambda: (_env("CDP_DEFAULT_URL") or "").strip() or ("https://" + ".".join(("www", "google", "com"))))
    cdp_reuse_browser: bool = field(default_factory=lambda: _envb("CDP_REUSE_BROWSER", True))
    vm_url: str | None = field(default_factory=lambda: _env("VM_URL"))
    vm_name: str | None = field(default_factory=lambda: _env("VM_NAME"))
    vm_token: str | None = field(default_factory=lambda: _env("VM_TOKEN"))
    vm_allow_insecure_http: bool = field(default_factory=lambda: _envb("VM_ALLOW_INSECURE_HTTP", False))

    home: Path = field(default_factory=lambda: Path(_env("HOME_DIR", str(Path.home() / ".fastcua"))))
    save_screenshots: bool = field(default_factory=lambda: _envb("SAVE_SHOTS", True))

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"
