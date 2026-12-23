"""Helpers for responses from OpenAI-compatible servers (local vLLM or a hosted API)."""
from __future__ import annotations


def _extra(obj) -> dict:
    return getattr(obj, "model_extra", None) or {}


def get_reasoning(msg) -> str:
    """Thinking text that a reasoning parser returned separately from `content`.

    vLLM names this field `reasoning_content` (older) or `reasoning` (newer); hosted APIs such as
    OpenRouter use `reasoning`. Empty string when the server sent none.
    """
    extra = _extra(msg)
    return getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) \
        or extra.get("reasoning_content") or extra.get("reasoning") or ""


def response_provider(resp) -> str | None:
    """Upstream provider named by a routing API (OpenRouter's top-level `provider`), else None."""
    p = _extra(resp).get("provider")
    return str(p) if p else None


def choice_error(choice) -> str | None:
    """Error a router reported inside an HTTP-200 choice, so it is not scored as a real answer."""
    err = _extra(choice).get("error")
    if err:
        return str(err)
    if choice.finish_reason == "error":
        return "finish_reason=error"
    return None
