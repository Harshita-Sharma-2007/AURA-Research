"""OpenAI-compatible Chat Completions provider adapter for AURA-AgentBench v0.2.

IMPORTANT:
- Uses Python standard library (``urllib.request``, ``json``, ``os``) only.
- Supports local or remote OpenAI-compatible ``/v1/chat/completions`` endpoints.
- API keys are optional (for local servers) and are NEVER hardcoded, logged,
  or exposed in exception messages or ``repr()``.
- Does NOT silently retry failed HTTP requests.
- Does NOT access ``benchmarks/evaluation/references.json``.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from aura_research.llm_agent.interfaces import ProviderResponse, ToolCall

DEFAULT_TIMEOUT_SECONDS = 30.0
_MAX_ERROR_BODY_CHARS = 500
_SECRET_ENV_SUBSTRINGS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._\-+/=]+)")


class OpenAICompatibleProviderError(RuntimeError):
    """Sanitized error raised when an OpenAI-compatible endpoint request fails."""


def _scrub_secrets(text: str, api_key: str | None = None) -> str:
    """Redact any API key, Bearer token, or secret env-var values from error text."""
    sanitized = text
    if api_key and api_key.strip():
        sanitized = sanitized.replace(api_key.strip(), "[REDACTED]")
    for key, value in os.environ.items():
        if (
            value
            and len(value) >= 8
            and any(tag in key.upper() for tag in _SECRET_ENV_SUBSTRINGS)
        ):
            sanitized = sanitized.replace(value, "[REDACTED]")
    sanitized = _BEARER_RE.sub(r"\1[REDACTED]", sanitized)
    return sanitized


def _normalize_completions_url(base_url: str) -> str:
    """Validate and normalize a base URL to a ``.../chat/completions`` endpoint."""
    cleaned = base_url.strip()
    if not cleaned:
        raise ValueError("base_url must be a non-empty URL string.")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"base_url must be an http:// or https:// URL with host, got {base_url!r}."
        )
    trimmed = cleaned.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


def convert_tools_to_openai(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert provider-independent tool schemas into OpenAI function tool format."""
    converted: list[dict[str, Any]] = []
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise TypeError(f"tools[{idx}] must be a dict, got {type(tool).__name__}.")
        if "type" in tool and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            converted.append(copy.deepcopy(tool))
            continue
        name = tool.get("name")
        description = tool.get("description", "")
        parameters = tool.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tools[{idx}] must define a non-empty string 'name'.")
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(description),
                    "parameters": copy.deepcopy(parameters),
                },
            }
        )
    return converted


def convert_messages_to_openai(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal loop conversation messages into OpenAI Chat Completions format."""
    converted: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise TypeError(f"messages[{idx}] must be a dict, got {type(msg).__name__}.")
        role = msg.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages[{idx}] must define a non-empty string 'role'.")

        entry: dict[str, Any] = {"role": role}
        if "content" in msg:
            entry["content"] = msg["content"]

        if role == "assistant" and msg.get("tool_calls"):
            raw_calls = msg["tool_calls"]
            if not isinstance(raw_calls, (list, tuple)):
                raise TypeError(f"messages[{idx}]['tool_calls'] must be a sequence.")
            openai_calls: list[dict[str, Any]] = []
            for call in raw_calls:
                if not isinstance(call, dict):
                    raise TypeError("Each serialized tool_call must be a dict.")
                if call.get("type") == "function" and isinstance(call.get("function"), dict):
                    openai_calls.append(copy.deepcopy(call))
                else:
                    call_id = call.get("call_id") or call.get("id")
                    name = call.get("name")
                    arguments = call.get("arguments", {})
                    args_str = (
                        arguments
                        if isinstance(arguments, str)
                        else json.dumps(arguments, ensure_ascii=False)
                    )
                    openai_calls.append(
                        {
                            "id": str(call_id),
                            "type": "function",
                            "function": {
                                "name": str(name),
                                "arguments": args_str,
                            },
                        }
                    )
            entry["tool_calls"] = openai_calls
            if "content" not in entry:
                entry["content"] = None

        if role == "tool":
            if "tool_call_id" in msg:
                entry["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                entry["name"] = msg["name"]

        converted.append(entry)
    return converted


def parse_openai_response(
    payload: Any,
    *,
    provider_name: str,
    default_model_name: str,
    api_key: str | None = None,
) -> ProviderResponse:
    """Parse a decoded OpenAI Chat Completions JSON response into :class:`ProviderResponse`."""
    if not isinstance(payload, dict):
        raise OpenAICompatibleProviderError(
            f"Provider response JSON must be an object, got {type(payload).__name__}."
        )

    if payload.get("error"):
        err_obj = payload["error"]
        err_msg = (
            err_obj.get("message", str(err_obj))
            if isinstance(err_obj, dict)
            else str(err_obj)
        )
        raise OpenAICompatibleProviderError(
            f"Provider returned an error: {_scrub_secrets(str(err_msg), api_key)}"
        )

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenAICompatibleProviderError(
            "Provider response is missing a non-empty 'choices' list."
        )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise OpenAICompatibleProviderError(
            f"Provider response choices[0] must be an object, got {type(first_choice).__name__}."
        )

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise OpenAICompatibleProviderError(
            "Provider response choices[0] is missing a 'message' object."
        )

    text = message.get("content")
    if text is not None and not isinstance(text, str):
        raise OpenAICompatibleProviderError(
            f"Provider message 'content' must be a string or null, got {type(text).__name__}."
        )

    stop_reason = first_choice.get("finish_reason")
    if stop_reason is not None and not isinstance(stop_reason, str):
        raise OpenAICompatibleProviderError(
            f"Provider 'finish_reason' must be a string or null, got {type(stop_reason).__name__}."
        )

    raw_tool_calls = message.get("tool_calls")
    parsed_calls: list[ToolCall] = []
    if raw_tool_calls is not None:
        if not isinstance(raw_tool_calls, list):
            raise OpenAICompatibleProviderError(
                "Provider message 'tool_calls' must be a list when present."
            )
        for idx, item in enumerate(raw_tool_calls):
            if not isinstance(item, dict):
                raise OpenAICompatibleProviderError(
                    f"Provider tool_calls[{idx}] must be an object."
                )
            call_id = item.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                raise OpenAICompatibleProviderError(
                    f"Provider tool_calls[{idx}] is missing a non-empty string 'id'."
                )
            func = item.get("function")
            if not isinstance(func, dict):
                raise OpenAICompatibleProviderError(
                    f"Provider tool_calls[{idx}] is missing a 'function' object."
                )
            func_name = func.get("name")
            if not isinstance(func_name, str) or not func_name.strip():
                raise OpenAICompatibleProviderError(
                    f"Provider tool_calls[{idx}].function is missing a non-empty 'name'."
                )
            raw_args = func.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            elif isinstance(raw_args, str):
                try:
                    decoded_args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise OpenAICompatibleProviderError(
                        f"Provider tool_calls[{idx}].function.arguments is invalid JSON: {exc}"
                    ) from exc
                if not isinstance(decoded_args, dict):
                    raise OpenAICompatibleProviderError(
                        f"Provider tool_calls[{idx}].function.arguments must decode to a JSON object."
                    )
                parsed_args = decoded_args
            else:
                raise OpenAICompatibleProviderError(
                    f"Provider tool_calls[{idx}].function.arguments must be a JSON string or object."
                )
            parsed_calls.append(
                ToolCall(call_id=call_id, name=func_name, arguments=parsed_args)
            )

    usage: dict[str, int] | None = None
    raw_usage = payload.get("usage")
    if isinstance(raw_usage, dict):
        extracted = {
            k: v
            for k, v in raw_usage.items()
            if isinstance(k, str)
            and k.strip()
            and not isinstance(v, bool)
            and isinstance(v, int)
            and v >= 0
        }
        if extracted:
            usage = extracted

    resp_model = payload.get("model")
    if not isinstance(resp_model, str) or not resp_model.strip():
        resp_model = default_model_name

    return ProviderResponse(
        text=text,
        tool_calls=tuple(parsed_calls),
        provider=provider_name,
        model_name=resp_model,
        usage=usage,
        stop_reason=stop_reason,
    )


class OpenAICompatibleProvider:
    """Provider adapter for OpenAI-compatible Chat Completions HTTP endpoints."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        provider_name: str = "openai_compatible",
    ) -> None:
        resolved_model = (
            model_name if model_name is not None else os.environ.get("AURA_LLM_MODEL")
        )
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError(
                "model_name must be provided or set via AURA_LLM_MODEL."
            )

        resolved_base_url = (
            base_url if base_url is not None else os.environ.get("AURA_LLM_BASE_URL")
        )
        if not isinstance(resolved_base_url, str) or not resolved_base_url.strip():
            raise ValueError(
                "base_url must be provided or set via AURA_LLM_BASE_URL."
            )

        resolved_api_key = (
            api_key if api_key is not None else os.environ.get("AURA_LLM_API_KEY")
        )
        if resolved_api_key is not None:
            if not isinstance(resolved_api_key, str):
                raise TypeError("api_key must be a string or None.")
            resolved_api_key = resolved_api_key.strip() or None

        if timeout is None:
            env_timeout = os.environ.get("AURA_LLM_TIMEOUT")
            if env_timeout is not None and env_timeout.strip():
                try:
                    resolved_timeout = float(env_timeout.strip())
                except ValueError as exc:
                    raise ValueError(
                        f"AURA_LLM_TIMEOUT must be a positive number, got {env_timeout!r}."
                    ) from exc
            else:
                resolved_timeout = DEFAULT_TIMEOUT_SECONDS
        else:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise TypeError(
                    f"timeout must be a positive number, got {type(timeout).__name__}."
                )
            resolved_timeout = float(timeout)

        if not math.isfinite(resolved_timeout) or resolved_timeout <= 0.0:
            raise ValueError(
                f"timeout must be finite and > 0, got {resolved_timeout!r}."
            )

        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError("provider_name must be a non-empty string.")

        self.provider_name: str = provider_name.strip()
        self.model_name: str = resolved_model.strip()
        self.base_url: str = resolved_base_url.strip().rstrip("/")
        self.endpoint_url: str = _normalize_completions_url(resolved_base_url)
        self.timeout: float = resolved_timeout
        self._api_key: str | None = resolved_api_key

    def __repr__(self) -> str:
        """Return a safe representation that never reveals API credentials."""
        return (
            f"OpenAICompatibleProvider(provider_name={self.provider_name!r}, "
            f"model_name={self.model_name!r}, endpoint_url={self.endpoint_url!r}, "
            f"timeout={self.timeout!r}, has_api_key={self._api_key is not None})"
        )

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        temperature: float = 0.0,
    ) -> ProviderResponse:
        """Send a Chat Completions request and return a normalized :class:`ProviderResponse`."""
        if isinstance(messages, (str, bytes, dict)) or not isinstance(messages, Sequence):
            raise TypeError(
                f"messages must be a sequence of dicts, got {type(messages).__name__}."
            )
        if isinstance(tools, (str, bytes, dict)) or not isinstance(tools, Sequence):
            raise TypeError(
                f"tools must be a sequence of dicts, got {type(tools).__name__}."
            )
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(
                f"temperature must be a number, got {type(temperature).__name__}."
            )
        temp_float = float(temperature)
        if not math.isfinite(temp_float) or temp_float < 0.0 or temp_float > 2.0:
            raise ValueError(
                f"temperature must be finite and within [0.0, 2.0], got {temp_float!r}."
            )

        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": convert_messages_to_openai(messages),
            "temperature": temp_float,
        }
        converted_tools = convert_tools_to_openai(tools)
        if converted_tools:
            body["tools"] = converted_tools

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            url=self.endpoint_url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:_MAX_ERROR_BODY_CHARS]
            except Exception:
                err_body = ""
            safe_detail = _scrub_secrets(err_body or str(exc.reason), self._api_key)
            raise OpenAICompatibleProviderError(
                f"HTTP {exc.code} from provider endpoint: {safe_detail}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OpenAICompatibleProviderError(
                f"Request to provider endpoint timed out after {self.timeout}s."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OpenAICompatibleProviderError(
                    f"Request to provider endpoint timed out after {self.timeout}s."
                ) from exc
            safe_reason = _scrub_secrets(str(exc.reason), self._api_key)
            raise OpenAICompatibleProviderError(
                f"Connection error communicating with provider endpoint: {safe_reason}"
            ) from exc
        except OSError as exc:
            safe_msg = _scrub_secrets(str(exc), self._api_key)
            raise OpenAICompatibleProviderError(
                f"Network error communicating with provider endpoint: {safe_msg}"
            ) from exc

        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OpenAICompatibleProviderError(
                f"Provider returned invalid JSON: {exc}"
            ) from exc

        return parse_openai_response(
            decoded,
            provider_name=self.provider_name,
            default_model_name=self.model_name,
            api_key=self._api_key,
        )
