"""Safe execution trace serialization and persistence for AURA-AgentBench v0.2.

IMPORTANT:
- Uses Python standard library utilities (``json``, ``pathlib``, ``datetime``,
  ``re``, ``os``) only.
- Redacts secret keys/values containing ``API_KEY``, ``SECRET``, ``TOKEN``, or
  ``PASSWORD`` (while preserving integer token-usage counts inside ``usage``).
- Never accesses or writes into ``benchmarks/evaluation/``.
- Prevents path traversal when constructing default trace file paths.
- Never executes content from loaded trace files.
- These utilities record and inspect executions; they are NOT an AI agent.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aura_research.llm_agent.interfaces import AgentStep, AgentTrace

TRACE_SCHEMA_VERSION = "0.2.0"

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACE_DIR = _REPO_ROOT / "experiments" / "agent_runs"
FORBIDDEN_TRACE_DIR = _REPO_ROOT / "benchmarks" / "evaluation"

_SECRET_TAGS: tuple[str, ...] = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_INLINE_SECRET_RE = re.compile(
    r"(?i)\b((?:[A-Z0-9_]*?(?:API_KEY|SECRET|TOKEN|PASSWORD))\s*[:=]\s*)([\"']?)([^\s\"',;\}]+)\2"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._\-+/=]+)")

REQUIRED_TRACE_KEYS: tuple[str, ...] = (
    "task_id",
    "provider",
    "model_name",
    "timestamp",
    "temperature",
    "max_steps",
    "prompt_messages",
    "steps",
    "stop_reason",
    "usage",
    "is_synthetic",
    "is_mock",
)

_REQUIRED_STEP_KEYS: tuple[str, ...] = ("step_index", "response", "tool_results")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _validate_utc_iso_timestamp(timestamp: Any) -> str:
    """Verify ``timestamp`` is a valid ISO 8601 string representing UTC."""
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("Trace timestamp must be a non-empty ISO 8601 UTC string.")
    normalized = timestamp.strip()
    parse_target = normalized[:-1] + "+00:00" if normalized.endswith("Z") else normalized
    try:
        parsed = datetime.fromisoformat(parse_target)
    except ValueError as exc:
        raise ValueError(
            f"Trace timestamp {timestamp!r} is not valid ISO 8601: {exc}"
        ) from exc
    if parsed.tzinfo is None:
        raise ValueError(
            f"Trace timestamp {timestamp!r} must include explicit UTC timezone info."
        )
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(
            f"Trace timestamp {timestamp!r} must use UTC offset (+00:00 or Z)."
        )
    return parsed.astimezone(timezone.utc).isoformat()


def _redact_string_secrets(text: str) -> str:
    """Scrub active secret env-var values and inline credential assignments."""
    sanitized = text
    for key, value in os.environ.items():
        if value and len(value) >= 8 and any(tag in key.upper() for tag in _SECRET_TAGS):
            sanitized = sanitized.replace(value, "[REDACTED]")
    sanitized = _INLINE_SECRET_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _BEARER_RE.sub(r"\1[REDACTED]", sanitized)
    return sanitized


def _is_secret_key(key: str, value: Any, *, in_usage: bool) -> bool:
    """Return True if a dictionary key likely holds a credential/secret."""
    if in_usage and isinstance(value, int) and not isinstance(value, bool):
        return False
    upper = key.upper()
    return any(tag in upper for tag in _SECRET_TAGS)


def sanitize_trace_data(obj: Any, *, _in_usage: bool = False) -> Any:
    """Recursively copy a JSON-like structure while redacting secret keys/values."""
    if isinstance(obj, str):
        return _redact_string_secrets(obj)
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, raw_val in obj.items():
            key_str = str(raw_key)
            safe_key = _redact_string_secrets(key_str)
            if _is_secret_key(key_str, raw_val, in_usage=_in_usage):
                cleaned[safe_key] = "[REDACTED]"
            else:
                cleaned[safe_key] = sanitize_trace_data(
                    raw_val,
                    _in_usage=(key_str == "usage" and isinstance(raw_val, dict)),
                )
        return cleaned
    if isinstance(obj, list):
        return [sanitize_trace_data(item, _in_usage=False) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_trace_data(item, _in_usage=False) for item in obj]
    return obj


def _is_within_directory(candidate: Path, directory: Path) -> bool:
    """Check whether resolved ``candidate`` lies inside resolved ``directory``."""
    try:
        candidate.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _validate_trace_output_path(path: Path) -> Path:
    """Resolve and validate that ``path`` is a ``.json`` file outside evaluation dirs."""
    resolved = path.resolve()
    if _is_within_directory(resolved, FORBIDDEN_TRACE_DIR):
        raise ValueError(
            "Trace files must not be written inside 'benchmarks/evaluation/'."
        )
    if resolved.suffix.lower() != ".json":
        raise ValueError(
            f"Trace output path must end with '.json', got {resolved.name!r}."
        )
    return resolved


def build_safe_trace_path(
    filename: str,
    base_dir: Path | None = None,
) -> Path:
    """Build a traversal-safe trace file path inside ``base_dir``."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Trace filename must be a non-empty string.")
    cleaned = filename.strip()
    if "\x00" in cleaned:
        raise ValueError("Trace filename must not contain null bytes.")
    if "/" in cleaned or "\\" in cleaned or _WINDOWS_DRIVE_RE.match(cleaned):
        raise ValueError(
            "Trace filename must be a simple basename without directory separators."
        )
    if cleaned in (".", "..") or ".." in Path(cleaned).parts:
        raise ValueError("Path traversal segments are forbidden in trace filename.")
    if Path(cleaned).name != cleaned or Path(cleaned).is_absolute():
        raise ValueError("Trace filename must be a simple basename.")
    if not cleaned.lower().endswith(".json"):
        raise ValueError("Trace filename must end with '.json'.")

    target_base = (DEFAULT_TRACE_DIR if base_dir is None else Path(base_dir)).resolve()
    if _is_within_directory(target_base, FORBIDDEN_TRACE_DIR):
        raise ValueError(
            "Trace base directory must not be inside 'benchmarks/evaluation/'."
        )

    candidate = (target_base / cleaned).resolve()
    if not _is_within_directory(candidate, target_base):
        raise ValueError("Resolved trace path escapes the allowed base directory.")
    return _validate_trace_output_path(candidate)


def _generate_default_filename(trace: AgentTrace) -> str:
    """Create a deterministic, filesystem-safe JSON filename for a trace."""
    safe_task = re.sub(r"[^A-Za-z0-9._-]+", "_", trace.task_id).strip("_") or "task"
    safe_provider = re.sub(r"[^A-Za-z0-9._-]+", "_", trace.provider).strip("_") or "provider"
    stamp = _validate_utc_iso_timestamp(trace.timestamp).replace(":", "").replace("-", "")
    stamp = stamp.replace("+", "_").replace(".", "_")
    return f"{safe_task}_{safe_provider}_{stamp}.json"


def serialize_step(step: AgentStep) -> dict[str, Any]:
    """Convert an :class:`AgentStep` into a redacted JSON-serializable dict."""
    if not isinstance(step, AgentStep):
        raise TypeError(f"Expected AgentStep, got {type(step).__name__}.")
    data = sanitize_trace_data(step.to_dict())
    json.dumps(data, allow_nan=False)
    return data


def serialize_trace(trace: AgentTrace) -> dict[str, Any]:
    """Convert an :class:`AgentTrace` into a redacted JSON-serializable dict."""
    if not isinstance(trace, AgentTrace):
        raise TypeError(f"Expected AgentTrace, got {type(trace).__name__}.")
    normalized_ts = _validate_utc_iso_timestamp(trace.timestamp)
    raw = trace.to_dict()
    raw["timestamp"] = normalized_ts
    data = sanitize_trace_data(raw)
    data["trace_schema_version"] = TRACE_SCHEMA_VERSION
    data["recorded_at_utc"] = utc_now_iso()
    json.dumps(data, allow_nan=False)
    return data


def _validate_loaded_trace_dict(data: Any) -> dict[str, Any]:
    """Verify basic structural integrity of a loaded trace JSON payload."""
    if not isinstance(data, dict):
        raise ValueError(
            f"Trace JSON top-level value must be an object (dict), got {type(data).__name__}."
        )
    missing = [key for key in REQUIRED_TRACE_KEYS if key not in data]
    if missing:
        raise ValueError(f"Trace JSON is missing required field(s): {missing}.")
    _validate_utc_iso_timestamp(data["timestamp"])
    if not isinstance(data["task_id"], str) or not data["task_id"].strip():
        raise ValueError("Trace field 'task_id' must be a non-empty string.")
    if not isinstance(data["provider"], str) or not data["provider"].strip():
        raise ValueError("Trace field 'provider' must be a non-empty string.")
    if not isinstance(data["model_name"], str) or not data["model_name"].strip():
        raise ValueError("Trace field 'model_name' must be a non-empty string.")
    if not isinstance(data["prompt_messages"], list):
        raise ValueError("Trace field 'prompt_messages' must be a list.")
    if not isinstance(data["steps"], list):
        raise ValueError("Trace field 'steps' must be a list.")
    for idx, step in enumerate(data["steps"]):
        if not isinstance(step, dict):
            raise ValueError(f"Trace step[{idx}] must be a dict.")
        step_missing = [key for key in _REQUIRED_STEP_KEYS if key not in step]
        if step_missing:
            raise ValueError(
                f"Trace step[{idx}] is missing required field(s): {step_missing}."
            )
    if not isinstance(data["is_synthetic"], bool):
        raise ValueError("Trace field 'is_synthetic' must be a bool.")
    if not isinstance(data["is_mock"], bool):
        raise ValueError("Trace field 'is_mock' must be a bool.")
    return sanitize_trace_data(data)


def save_trace(
    trace: AgentTrace,
    output_path: Path | str | None = None,
    *,
    filename: str | None = None,
    base_dir: Path | str | None = None,
) -> Path:
    """Serialize, redact, and persist an :class:`AgentTrace` as strict UTF-8 JSON.

    Target path resolution rules:
    - If ``output_path`` is supplied, it must be a ``.json`` path outside
      ``benchmarks/evaluation/``. Cannot be combined with ``filename``.
    - Otherwise, ``filename`` (or an auto-generated UTC-stamped basename) is
      validated against path traversal inside ``base_dir`` (default:
      ``experiments/agent_runs/``).
    """
    if output_path is not None and filename is not None:
        raise ValueError("Specify either 'output_path' or 'filename', not both.")

    payload = serialize_trace(trace)

    if output_path is not None:
        target = _validate_trace_output_path(Path(output_path))
    else:
        chosen_name = _generate_default_filename(trace) if filename is None else filename
        target = build_safe_trace_path(
            chosen_name,
            base_dir=None if base_dir is None else Path(base_dir),
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def load_trace(path: Path | str) -> dict[str, Any]:
    """Safely load, validate, and redact a saved trace JSON file.

    Never executes any content from the loaded file.
    """
    trace_path = Path(path)
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file does not exist: {trace_path}")
    if not trace_path.is_file():
        raise ValueError(f"Trace path is not a regular file: {trace_path}")

    try:
        raw_text = trace_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read trace file safely: {exc}") from exc

    if not raw_text.strip():
        raise ValueError("Trace file is empty.")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Trace file contains malformed JSON: {exc}") from exc

    return _validate_loaded_trace_dict(data)
