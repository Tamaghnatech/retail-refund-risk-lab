from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Response,
    status,
)

from refund_fraud.runtime import (
    ScoringRuntime,
    load_scoring_runtime,
)
from refund_fraud.schemas import (
    HealthResponse,
    ReadinessResponse,
    RefundScoreRequest,
    RefundScoreResponse,
    ScoreComponents,
)

audit_logger = logging.getLogger("refund_fraud.audit")

audit_logger.setLevel(logging.INFO)


RUNTIME_LOAD_ERRORS = (
    FileNotFoundError,
    OSError,
    KeyError,
    ValueError,
    TypeError,
    AttributeError,
    ImportError,
    EOFError,
)


def get_runtime() -> ScoringRuntime:
    """Resolve the cached scoring runtime."""

    try:
        return load_scoring_runtime()

    except RUNTIME_LOAD_ERRORS as error:
        raise HTTPException(
            status_code=(status.HTTP_503_SERVICE_UNAVAILABLE),
            detail=("Scoring runtime is unavailable."),
        ) from error


def write_audit_event(
    *,
    request_id: str,
    event_id: str,
    response: RefundScoreResponse,
) -> None:
    """Write structured decision telemetry without customer data."""

    audit_event = {
        "timestamp": (datetime.now(UTC).isoformat()),
        "event_type": ("REFUND_RISK_DECISION"),
        "request_id": request_id,
        "event_id": event_id,
        "decision": response.decision,
        "model_output": (response.scores.model_output),
        "model_evidence": (response.scores.model_evidence),
        "heuristic_raw_score": (response.scores.heuristic_raw_score),
        "hybrid_score": (response.scores.hybrid_score),
        "hard_block": (response.hard_block),
        "triggered_rules": (response.triggered_rules),
        "model_version": (response.model_version),
        "policy_name": (response.policy_name),
        "policy_version": (response.policy_version),
        "decision_policy_version": (response.decision_policy_version),
    }

    audit_logger.info(
        json.dumps(
            audit_event,
            separators=(",", ":"),
        )
    )


@asynccontextmanager
async def lifespan(
    application: FastAPI,
) -> AsyncIterator[None]:
    """Warm the runtime while keeping liveness independent."""

    try:
        runtime = load_scoring_runtime()

        application.state.model_loaded = True

        application.state.policy_loaded = True

        application.state.runtime_error = None

        application.state.model_version = runtime.model_version

        application.state.policy_version = runtime.policy_version

    except RUNTIME_LOAD_ERRORS as error:
        application.state.model_loaded = False

        application.state.policy_loaded = False

        application.state.runtime_error = str(error)

        application.state.model_version = None

        application.state.policy_version = None

    yield


app = FastAPI(
    title="Refund Risk Decision API",
    version="1.0.0",
    description=(
        "Portfolio-safe miniature retail refund-risk "
        "service combining XGBoost and deterministic policy."
    ),
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Platform"],
)
def health() -> HealthResponse:
    """Liveness endpoint independent of model readiness."""

    return HealthResponse(status="UP")


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Platform"],
)
def readiness(
    response: Response,
) -> ReadinessResponse:
    """Confirm that both model and policy are available."""

    try:
        runtime = load_scoring_runtime()

    except RUNTIME_LOAD_ERRORS:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return ReadinessResponse(
            status="NOT_READY",
            model_loaded=False,
            policy_loaded=False,
        )

    return ReadinessResponse(
        status="READY",
        model_loaded=True,
        policy_loaded=True,
        model_version=(runtime.model_version),
        policy_version=(runtime.policy_version),
    )


@app.post(
    "/v1/score",
    response_model=RefundScoreResponse,
    tags=["Decisions"],
)
def score_refund(
    payload: RefundScoreRequest,
    runtime: Annotated[
        ScoringRuntime,
        Depends(get_runtime),
    ],
    request_id_header: Annotated[
        str | None,
        Header(
            alias="X-Request-ID",
            min_length=1,
            max_length=100,
        ),
    ] = None,
) -> RefundScoreResponse:
    """Score one refund request through model and policy controls."""

    request_id = request_id_header or str(uuid4())

    record = payload.to_engine_record()

    decision = runtime.engine.decide(
        record=record,
        manual_review_threshold=(runtime.manual_review_threshold),
    )

    result = RefundScoreResponse(
        request_id=request_id,
        event_id=payload.event_id,
        decision=decision.action,
        reason=decision.reason,
        scores=ScoreComponents(
            model_output=(decision.score.model_output),
            model_evidence=(decision.score.model_evidence),
            heuristic_raw_score=(decision.score.heuristic_raw_score),
            heuristic_score=(decision.score.heuristic_score),
            hybrid_score=(decision.score.hybrid_score),
        ),
        hard_block=(decision.score.hard_block),
        triggered_rules=list(decision.score.triggered_rules),
        model_version=(runtime.model_version),
        policy_name=(runtime.policy_name),
        policy_version=(runtime.policy_version),
        decision_policy_version=(runtime.decision_policy_version),
        label_warning=(
            "Model evaluation uses semi-synthetic fraud labels; "
            "this response is an engineering demonstration."
        ),
    )

    write_audit_event(
        request_id=request_id,
        event_id=payload.event_id,
        response=result,
    )

    return result
