from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

VLM_LOG_LOCK = threading.Lock()
_VLM_SEMAPHORE_LOCK = threading.Lock()
_VLM_SEMAPHORE = None

def _get_vlm_semaphore() -> Optional[threading.Semaphore]:
    """Global VLM concurrency limiter to reduce timeouts under threaded eval."""
    global _VLM_SEMAPHORE
    with _VLM_SEMAPHORE_LOCK:
        if _VLM_SEMAPHORE is not None:
            return _VLM_SEMAPHORE
        try:
            max_inflight = int(os.getenv("VLM_MAX_INFLIGHT", "4"))
        except ValueError:
            max_inflight = 4
        if max_inflight <= 0:
            _VLM_SEMAPHORE = None
        else:
            _VLM_SEMAPHORE = threading.Semaphore(max_inflight)
        return _VLM_SEMAPHORE

@dataclass
class VLMSettings:
    api_key: str
    model: str
    base_url: str
    timeout_s: float
    max_tokens: int
    retries: int

def load_vlm_settings_from_env() -> Optional[VLMSettings]:
    """Load model settings from env vars. Returns None if API key is missing."""
    api_key = os.getenv("VLM_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("VLM_MODEL", "gpt-4o")
    base_url = os.getenv("VLM_BASE_URL", "https://api.openai.com/v1")

    try:
        timeout_s = float(os.getenv("VLM_TIMEOUT", "120"))
    except ValueError:
        timeout_s = 120.0

    try:
        max_tokens = int(os.getenv("VLM_MAX_TOKENS", "512"))
    except ValueError:
        max_tokens = 512

    try:
        retries = int(os.getenv("VLM_RETRIES", "1"))
    except ValueError:
        retries = 1

    return VLMSettings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        retries=max(retries, 0),
    )


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_json_config(config_path: Optional[str]) -> Dict:
    """Load JSON config from file. Returns empty dict if file is missing/invalid."""
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return {}
    except Exception as e:
        print(f"Warning: failed to read config file {path}: {e}", file=sys.stderr)
        return {}


def load_vlm_settings_from_config(config_path: Optional[str]) -> Optional[VLMSettings]:
    """Load VLM settings from JSON config file. Returns None if API key is absent."""
    cfg = load_json_config(config_path)
    if not cfg:
        return None

    api_key = str(cfg.get("api_key", "")).strip()
    api_key_env = str(cfg.get("api_key_env", "")).strip()
    if not api_key and api_key_env:
        api_key = os.getenv(api_key_env, "").strip()

    if not api_key:
        return None

    model = str(cfg.get("model", "gpt-4o")).strip() or "gpt-4o"
    base_url = str(cfg.get("base_url", "https://api.openai.com/v1")).strip()
    if not base_url:
        base_url = "https://api.openai.com/v1"

    timeout_s = _safe_float(cfg.get("timeout_s", 120), 120.0)
    max_tokens = _safe_int(cfg.get("max_tokens", 512), 512)
    retries = max(_safe_int(cfg.get("retries", 1), 1), 0)

    return VLMSettings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        retries=retries,
    )


def resolve_vlm_settings(config_path: Optional[str]) -> Optional[VLMSettings]:
    """Resolve settings in priority: config file > env variables."""
    cfg_settings = load_vlm_settings_from_config(config_path)
    if cfg_settings is not None:
        return cfg_settings
    return load_vlm_settings_from_env()


def resolve_verbose(config_path: Optional[str]) -> bool:
    """Resolve verbose flag in priority: config file > env variables."""
    cfg = load_json_config(config_path)
    if "verbose" in cfg:
        return bool(cfg.get("verbose"))
    return os.getenv("ILLUSION_BUSTER_VERBOSE", "0").strip() == "1"


def resolve_vlm_log_path(config_path: Optional[str]) -> Optional[str]:
    """Resolve optional VLM JSONL log path in priority: config file > env."""
    env_override = os.getenv("VLM_LOG_PATH", "").strip()
    if env_override:
        return str(Path(env_override).expanduser())

    cfg = load_json_config(config_path)
    if "vlm_log_path" in cfg:
        value = str(cfg.get("vlm_log_path", "")).strip()
    else:
        value = os.getenv("ILLUSION_BUSTER_VLM_LOG_PATH", "").strip()
    if not value:
        return None
    return str(Path(value).expanduser())


def resolve_count_bias(config_path: Optional[str]) -> Tuple[int, int]:
    """Resolve COUNT_DIGITS bias parameters (alpha, beta) from config/env.

    These are inference-time constants; they must not be learned from test labels.
    Priority: env override > config file > defaults.
    """
    cfg = load_json_config(config_path)
    alpha = _safe_int(cfg.get("count_missing_alpha", 0), 0)
    beta = _safe_int(cfg.get("count_bias_beta", 0), 0)

    env_alpha = os.getenv("ILLUSION_BUSTER_COUNT_MISSING_ALPHA", "").strip()
    env_beta = os.getenv("ILLUSION_BUSTER_COUNT_BIAS_BETA", "").strip()
    if env_alpha:
        alpha = _safe_int(env_alpha, alpha)
    if env_beta:
        beta = _safe_int(env_beta, beta)
    return int(alpha), int(beta)
