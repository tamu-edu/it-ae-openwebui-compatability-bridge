from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Settings:
    openwebui_base_url: str
    openwebui_token: str
    default_model: str | None
    model_aliases: dict[str, str] = field(default_factory=dict)
    bind_host: str = "0.0.0.0"
    bind_port: int = 8080
    log_level: str = "info"
    request_timeout_s: float = 600.0
    incoming_shared_secret: str | None = None

    def resolve_model(self, requested: str | None) -> str:
        if requested and requested in self.model_aliases:
            return self.model_aliases[requested]
        if self.default_model:
            return self.default_model
        if requested:
            return requested
        raise ValueError(
            "No model resolved: request had no model and OPENWEBUI_MODEL is unset"
        )


def _load_aliases(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    aliases = data.get("aliases") or data
    if not isinstance(aliases, dict):
        raise ValueError(f"models.yaml must be a mapping; got {type(aliases).__name__}")
    return {str(k): str(v) for k, v in aliases.items()}


def load_settings() -> Settings:
    base_url = os.environ.get("OPENWEBUI_BASE_URL")
    token = os.environ.get("OPENWEBUI_TOKEN")
    if not base_url:
        raise RuntimeError("OPENWEBUI_BASE_URL is required")
    if not token:
        raise RuntimeError("OPENWEBUI_TOKEN is required")
    return Settings(
        openwebui_base_url=base_url.rstrip("/"),
        openwebui_token=token,
        default_model=os.environ.get("OPENWEBUI_MODEL") or None,
        model_aliases=_load_aliases(os.environ.get("OPENWEBUI_MODELS_FILE")),
        bind_host=os.environ.get("BRIDGE_BIND_HOST", "0.0.0.0"),
        bind_port=int(os.environ.get("BRIDGE_BIND_PORT", "8080")),
        log_level=os.environ.get("BRIDGE_LOG_LEVEL", "info"),
        request_timeout_s=float(os.environ.get("BRIDGE_REQUEST_TIMEOUT_S", "600")),
        incoming_shared_secret=os.environ.get("BRIDGE_SHARED_SECRET") or None,
    )
