"""Stdlib OpenAI-compatible provider adapter with strict secret hygiene and cost budgets."""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


class ProviderError(RuntimeError):
    """Raised on HTTP, configuration, or response-format failures."""


class BudgetExceededError(ProviderError):
    """Raised before or after a call exceeds configured iteration/token/cost limits."""


@dataclass
class ProviderBudget:
    """Hard spending and request limits required by §12 of the specification."""

    max_requests: int = 8
    max_total_tokens: int = 32_000
    max_estimated_usd: float = 1.0
    usd_per_1k_prompt_tokens: float = 0.005
    usd_per_1k_completion_tokens: float = 0.015
    timeout_s: float = 60.0

    requests_used: int = field(default=0, init=False)
    prompt_tokens_used: int = field(default=0, init=False)
    completion_tokens_used: int = field(default=0, init=False)

    @property
    def total_tokens_used(self) -> int:
        return self.prompt_tokens_used + self.completion_tokens_used

    @property
    def estimated_usd_used(self) -> float:
        return (
            (self.prompt_tokens_used / 1000.0) * self.usd_per_1k_prompt_tokens
            + (self.completion_tokens_used / 1000.0) * self.usd_per_1k_completion_tokens
        )

    def check_before_call(self) -> None:
        if self.requests_used >= self.max_requests:
            raise BudgetExceededError(
                f"request budget exhausted ({self.requests_used}/{self.max_requests})"
            )
        if self.total_tokens_used >= self.max_total_tokens:
            raise BudgetExceededError(
                f"token budget exhausted ({self.total_tokens_used}/{self.max_total_tokens})"
            )
        if self.estimated_usd_used >= self.max_estimated_usd:
            raise BudgetExceededError(
                f"cost budget exhausted (${self.estimated_usd_used:.4f}/${self.max_estimated_usd:.4f})"
            )

    def record_usage(self, usage: Mapping[str, Any] | None) -> None:
        self.requests_used += 1
        if isinstance(usage, Mapping):
            self.prompt_tokens_used += max(0, int(usage.get("prompt_tokens", 0) or 0))
            self.completion_tokens_used += max(0, int(usage.get("completion_tokens", 0) or 0))

    def snapshot(self) -> dict[str, Any]:
        return {
            "requests_used": self.requests_used,
            "max_requests": self.max_requests,
            "prompt_tokens_used": self.prompt_tokens_used,
            "completion_tokens_used": self.completion_tokens_used,
            "total_tokens_used": self.total_tokens_used,
            "max_total_tokens": self.max_total_tokens,
            "estimated_usd_used": round(self.estimated_usd_used, 6),
            "max_estimated_usd": self.max_estimated_usd,
        }


TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _validate_endpoint(base_url: str) -> None:
    try:
        parts = urllib.parse.urlsplit(base_url)
        host = parts.hostname or ""
        _ = parts.port
        local = host in {"localhost", "127.0.0.1", "::1"}
        if not host or parts.username is not None or parts.password is not None or parts.query or parts.fragment or any(ord(c) < 33 or ord(c) > 126 or c == "\\" for c in base_url):
            raise ValueError
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise ValueError
    except (ValueError, UnicodeError):
        raise ValueError("base_url must be an explicit HTTPS endpoint (or HTTP loopback), without credentials, query or fragment") from None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _default_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        # No retry or redirect of a user-authorized POST/Bearer. Bound the raw
        # response before decoding; an error body must not enter user-visible logs.
        with urllib.request.build_opener(_NoRedirect()).open(req, timeout=timeout) as resp:
            body = resp.read(64 * 1024 + 1)
            if len(body) > 64 * 1024:
                raise ProviderError("provider response exceeds 64 KiB")
            raw = body.decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise ProviderError(f"provider HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise ProviderError(f"provider network error: {exc.reason}") from exc
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ProviderError(f"provider returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProviderError("provider response must be a JSON object")
    return parsed


class OpenAICompatibleAdapter:
    """OpenAI-compatible Chat Completions adapter (OpenAI, DeepSeek, Gemini compat, etc.).

    API keys are resolved exclusively from environment variables at request time
    and are never written to repr, logs, reports, or project files.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        budget: ProviderBudget | None = None,
        transport: TransportFn | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ):
        if not model.strip():
            raise ValueError("model must be non-empty")
        _validate_endpoint(base_url)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.budget = budget if budget is not None else ProviderBudget()
        self._transport = transport if transport is not None else _default_transport
        self._extra_headers = dict(extra_headers or {})

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleAdapter(model={self.model!r}, base_url={self.base_url!r}, "
            f"api_key_env={self.api_key_env!r}, requests_used={self.budget.requests_used})"
        )

    def _resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(
                f"missing API key in environment variable {self.api_key_env!r}"
            )
        return key

    @staticmethod
    def _scrub(text: str, secret: str) -> str:
        return text.replace(secret, "[REDACTED]") if secret else text

    @staticmethod
    def encode_png_data_uri(png: bytes | str | os.PathLike[str]) -> str:
        raw = png if isinstance(png, (bytes, bytearray)) else Path(png).read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("image payload must be a valid PNG")
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.budget.check_before_call()
        api_key = self._resolve_api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            **self._extra_headers,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = list(tools)

        try:
            response = self._transport(url, headers, payload, self.budget.timeout_s)
        except Exception as exc:
            raise ProviderError(self._scrub(str(exc), api_key)) from None

        self.budget.record_usage(response.get("usage"))
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("provider response missing choices")
        message = choices[0].get("message", {})
        return {
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls", []),
            "usage": response.get("usage", {}),
            "budget": self.budget.snapshot(),
        }

    def review_multiview_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        png_images: Sequence[bytes | str | os.PathLike[str]],
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Send rendered PNG views + geometry diagnostics and parse a JSON verdict."""
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for img in png_images:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self.encode_png_data_uri(img)},
                }
            )
        result = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_parts},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        raw_text = (result.get("content") or "").strip()
        if not raw_text:
            usage = result.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            reasoning_tokens = int(details.get("reasoning_tokens", 0) or 0)
            if reasoning_tokens > 0:
                raise ProviderError(
                    f"reviewer exhausted max_tokens on reasoning ({reasoning_tokens} tokens) and returned empty content"
                )
            raise ProviderError("reviewer returned empty content")
        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            raise ProviderError(f"reviewer did not return valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ProviderError("reviewer JSON payload must be an object")
        return {"review": parsed, "usage": result["usage"], "budget": result["budget"]}
