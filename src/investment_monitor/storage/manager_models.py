"""Tables for the money manager: playbook versions, the change log, decisions, API spend."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .models import Base

# All timestamps are naive UTC, like the rest of the database.


class PlaybookVersion(Base):
    """One immutable version of the prompt, rules and engine settings. The highest is in force."""

    __tablename__ = "playbook_versions"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)  # guidance part of the prompt
    rules: Mapped[dict] = mapped_column(JSON, nullable=False)  # rule id -> text
    settings: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class PlaybookChange(Base):
    """The change log: what changed, why, when it took effect, and how it turned out."""

    __tablename__ = "playbook_changes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(10), nullable=False)  # seed | change | rollback
    author: Mapped[str] = mapped_column(String(10), nullable=False)  # archie | operator
    from_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    to_version: Mapped[int] = mapped_column(Integer, nullable=False)
    target: Mapped[str] = mapped_column(String(60), nullable=False)
    old_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_effect: Mapped[str | None] = mapped_column(Text, nullable=True)
    proposed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    effective_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    review_after: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    verdict: Mapped[str | None] = mapped_column(String(12), nullable=True)  # kept | rolled_back
    verdict_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    verdict_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ManagerDecision(Base):
    """One buy, sell or hold call, with the prices needed to judge it later."""

    __tablename__ = "manager_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    paper: Mapped[bool] = mapped_column(nullable=False)
    playbook_version: Mapped[int] = mapped_column(Integer, nullable=False)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(4), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    invalidation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    price: Mapped[float | None] = mapped_column(Float, nullable=True)
    spy_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    # held | executed | failed | the code of the limit that blocked it
    outcome: Mapped[str] = mapped_column(String(40), nullable=False)


class LlmCall(Base):
    """Token use and list-price cost of one Claude call; the monthly cap sums these."""

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    called_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    purpose: Mapped[str] = mapped_column(String(20), nullable=False)
    model: Mapped[str] = mapped_column(String(60), nullable=False)
    stop_reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
