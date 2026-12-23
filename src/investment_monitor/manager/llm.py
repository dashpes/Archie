"""One structured Claude call, with a monthly spending cap."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, TypeVar

import anthropic
from loguru import logger
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select

from investment_monitor.storage import LlmCall, get_session

T = TypeVar("T", bound=BaseModel)

# List price in USD per million tokens: input, output, cache read. An unlisted model is
# charged at the highest rate, so the cap errs on the side of stopping early.
_PRICES = {
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
}
_HIGHEST = (10.0, 50.0, 1.0)
_MAX_TOKENS = 32_000
# Prompt size assumed for a call whose real usage is not known.
_PROMPT_TOKENS = 90_000


class LlmError(RuntimeError):
    """Claude gave no usable answer."""


class BudgetExceeded(LlmError):
    """The monthly API budget has no room for another call."""


def month_spend(now: datetime) -> float:
    """List-price spend since the first of the month (UTC)."""
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    with get_session() as session:
        stmt = select(func.sum(LlmCall.cost_usd)).where(LlmCall.called_at >= start)
        return float(session.scalar(stmt) or 0.0)


def ask(
    client: Any, output: type[T], *, purpose: str, model: str, effort: str, system: str,
    prompt: str, budget_usd: float, now: datetime,
) -> T:
    """Ask once, and once more if the answer does not match the schema."""
    error = ""
    for _attempt in range(2):
        spent = month_spend(now)
        if spent + _full_call_usd(model) > budget_usd:
            raise BudgetExceeded(
                f"Claude spend this month is ${spent:.2f}; the cap is ${budget_usd:.2f}"
            )
        try:
            response = _send(client, output, model=model, effort=effort, system=system, prompt=prompt)
        except anthropic.APIStatusError:
            raise  # refused before any output; not billed
        except Exception:
            # The stream broke. What was sent so far is billed, but the usage is lost.
            _save(LlmCall(called_at=now, purpose=purpose, model=model, stop_reason="broken",
                          input_tokens=_PROMPT_TOKENS, output_tokens=_MAX_TOKENS,
                          cost_usd=_full_call_usd(model)))
            raise
        _record(response, purpose, now)
        if response.stop_reason == "end_turn":
            # More than one text block means that a fallback model continued the answer.
            text = "".join(b.text for b in response.content if b.type == "text")
            try:
                return output.model_validate(json.loads(text))
            except (json.JSONDecodeError, ValidationError) as exc:
                error = f"answer did not match the schema: {exc}"
        elif response.stop_reason == "schema_enforcement_failed":
            error = "answer did not match the schema"
        else:
            raise LlmError(f"{purpose}: Claude stopped with {response.stop_reason}")
        logger.warning("{p}: {e}", p=purpose, e=error)
    raise LlmError(f"{purpose}: {error}")


def schema(output: type[BaseModel]) -> dict:
    """JSON schema of a model whose classes all forbid extra keys."""
    return output.model_json_schema()


def cost_usd(response: Any) -> float:
    """List-price cost. A refusal fallback adds one billed attempt per model that ran."""
    attempts = getattr(response.usage, "iterations", None) or [response.usage]
    return sum(
        _attempt_usd(getattr(a, "model", None) or response.model, a) for a in attempts
    )


def _attempt_usd(model: str, usage: Any) -> float:
    price_in, price_out, price_read = _PRICES.get(model, _HIGHEST)
    written = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (
        usage.input_tokens * price_in + written * price_in * 1.25
        + read * price_read + usage.output_tokens * price_out
    ) / 1_000_000


def _full_call_usd(model: str) -> float:
    """Cost of a call with a large prompt and the longest answer: the room it needs."""
    price_in, price_out, _read = _PRICES.get(model, _HIGHEST)
    return (_PROMPT_TOKENS * price_in + _MAX_TOKENS * price_out) / 1_000_000


def _send(client: Any, output: type[BaseModel], *, model: str, effort: str, system: str,
          prompt: str) -> Any:
    with client.beta.messages.stream(
        model=model,
        max_tokens=_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema(output)}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        return stream.get_final_message()


def _record(response: Any, purpose: str, now: datetime) -> None:
    _save(LlmCall(
        called_at=now, purpose=purpose, model=response.model, stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens,
        cost_usd=cost_usd(response),
    ))


def _save(call: LlmCall) -> None:
    # Its own session: the spend must be kept when the run that caused it fails.
    with get_session() as session:
        session.add(call)
