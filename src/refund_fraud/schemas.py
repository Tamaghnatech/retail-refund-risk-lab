from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

DecisionAction = Literal[
    "APPROVE",
    "MANUAL_REVIEW",
    "RESTRICT",
]

ReturnChannel = Literal[
    "STORE",
    "MAIL",
    "DROP_OFF",
]


class RefundScoreRequest(BaseModel):
    """Validated feature contract for one refund decision."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    event_id: str = Field(
        min_length=1,
        max_length=100,
        examples=["RETURN-2026-000001"],
    )

    gross_value: float = Field(
        ge=0,
        le=1_000_000,
        examples=[245.50],
    )

    line_count: int = Field(
        ge=1,
        le=10_000,
    )

    unique_skus: int = Field(
        ge=1,
        le=10_000,
    )

    total_units: float = Field(
        gt=0,
        le=1_000_000,
    )

    previous_purchase_count: int = Field(
        ge=0,
    )

    previous_cancellation_count: int = Field(
        ge=0,
    )

    historical_cancellation_rate: float = Field(
        ge=0,
        le=1,
    )

    historical_cancel_value_ratio: float = Field(
        ge=0,
        le=100,
    )

    matched_line_ratio: float = Field(
        ge=0,
        le=1,
    )

    matched_quantity_ratio: float = Field(
        ge=0,
        le=1,
    )

    matched_value_ratio: float = Field(
        ge=0,
        le=1,
    )

    exact_reversal_ratio: float = Field(
        ge=0,
        le=1,
    )

    median_days_since_purchase: float = Field(
        ge=-1,
        le=100_000,
    )

    customer_tenure_days: float = Field(
        ge=0,
        le=100_000,
    )

    hours_since_previous_event: float = Field(
        ge=-1,
        le=10_000_000,
    )

    receipt_present: int = Field(
        ge=0,
        le=1,
    )

    identity_mismatch: int = Field(
        ge=0,
        le=1,
    )

    condition_mismatch: int = Field(
        ge=0,
        le=1,
    )

    linked_accounts_30d: int = Field(
        ge=1,
        le=10_000,
    )

    returns_30d: int = Field(
        ge=0,
        le=10_000,
    )

    delivery_scan_consistent: int = Field(
        ge=0,
        le=1,
    )

    return_channel: ReturnChannel

    def to_engine_record(
        self,
    ) -> dict[str, float | int | str]:
        """Convert the public request into model-ready features."""

        record = self.model_dump()

        record["log_refund_amount"] = float(np.log1p(self.gross_value))

        return record


class ScoreComponents(BaseModel):
    """Inspectable evidence used by the decision controller."""

    model_output: float = Field(
        ge=0,
        le=1,
    )

    model_evidence: float = Field(
        ge=0,
        le=100,
    )

    heuristic_raw_score: float

    heuristic_score: float = Field(
        ge=0,
        le=100,
    )

    hybrid_score: float = Field(
        ge=0,
        le=100,
    )


class RefundScoreResponse(BaseModel):
    """Public scoring response with decision provenance."""

    request_id: str

    event_id: str

    decision: DecisionAction

    reason: str

    scores: ScoreComponents

    hard_block: bool

    triggered_rules: list[str]

    model_version: str

    policy_name: str

    policy_version: str

    decision_policy_version: str

    label_warning: str


class HealthResponse(BaseModel):
    status: Literal["UP"]


class ReadinessResponse(BaseModel):
    status: Literal[
        "READY",
        "NOT_READY",
    ]

    model_loaded: bool

    policy_loaded: bool

    model_version: str | None = None

    policy_version: str | None = None
