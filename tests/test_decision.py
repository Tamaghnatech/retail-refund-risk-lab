from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from refund_fraud.decision import (
    HybridDecisionEngine,
)
from refund_fraud.heuristics import (
    HeuristicEngine,
)
from refund_fraud.simulation import (
    MODEL_FEATURES,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = PROJECT_ROOT / "config" / "heuristics.yaml"


class FixedProbabilityModel:
    """Small deterministic model used for decision tests."""

    def __init__(
        self,
        fraud_probability: float,
    ) -> None:
        self.fraud_probability = fraud_probability

    def predict_proba(
        self,
        frame,
    ) -> np.ndarray:
        row_count = len(frame)

        legitimate_probability = 1 - self.fraud_probability

        return np.tile(
            [
                legitimate_probability,
                self.fraud_probability,
            ],
            (
                row_count,
                1,
            ),
        )


def build_record(
    **overrides,
) -> dict[str, float | int | str]:
    """Create one complete, low-risk refund request."""

    record: dict[
        str,
        float | int | str,
    ] = {
        "log_refund_amount": 4.5,
        "line_count": 2,
        "unique_skus": 2,
        "total_units": 2,
        "previous_purchase_count": 8,
        "previous_cancellation_count": 0,
        "historical_cancellation_rate": 0.0,
        "historical_cancel_value_ratio": 0.0,
        "matched_line_ratio": 1.0,
        "matched_quantity_ratio": 1.0,
        "matched_value_ratio": 1.0,
        "exact_reversal_ratio": 0.0,
        "median_days_since_purchase": 14.0,
        "customer_tenure_days": 300.0,
        "hours_since_previous_event": 72.0,
        "receipt_present": 1,
        "identity_mismatch": 0,
        "condition_mismatch": 0,
        "linked_accounts_30d": 1,
        "returns_30d": 0,
        "delivery_scan_consistent": 1,
        "return_channel": "STORE",
        "gross_value": 89.0,
    }

    record.update(overrides)

    missing_features = [feature for feature in MODEL_FEATURES if feature not in record]

    if missing_features:
        raise AssertionError(f"Test fixture is missing: {missing_features}")

    return record


def build_engine(
    probability: float,
) -> HybridDecisionEngine:
    """Construct the hybrid engine with production-demo policy."""

    model = FixedProbabilityModel(fraud_probability=probability)

    heuristics = HeuristicEngine.from_yaml(POLICY_PATH)

    return HybridDecisionEngine(
        model=model,
        heuristic_engine=heuristics,
        model_reference_threshold=0.1303,
        model_weight=0.72,
        heuristic_weight=0.28,
        restrict_threshold=70.0,
    )


def test_exact_reversal_protects_large_valid_reversal() -> None:
    engine = build_engine(probability=0.0003)

    record = build_record(
        gross_value=168_469.60,
        log_refund_amount=12.034,
        exact_reversal_ratio=1.0,
        matched_value_ratio=1.0,
        matched_line_ratio=1.0,
        matched_quantity_ratio=1.0,
    )

    decision = engine.decide(
        record=record,
        manual_review_threshold=47.20,
    )

    assert decision.action == "APPROVE"

    assert decision.score.heuristic_raw_score == -30.0

    assert decision.score.hybrid_score == 0.0

    assert "EXACT_REVERSAL_PROTECTION" in decision.score.triggered_rules


def test_hard_block_overrides_low_model_output() -> None:
    engine = build_engine(probability=0.01)

    record = build_record(
        identity_mismatch=1,
        condition_mismatch=1,
        matched_value_ratio=0.10,
    )

    decision = engine.decide(
        record=record,
        manual_review_threshold=47.20,
    )

    assert decision.action == "RESTRICT"
    assert decision.score.hard_block is True

    assert "IDENTITY_AND_CONDITION_MISMATCH" in decision.score.triggered_rules


def test_model_alone_cannot_create_hard_restriction() -> None:
    engine = build_engine(probability=0.95)

    record = build_record()

    decision = engine.decide(
        record=record,
        manual_review_threshold=47.20,
    )

    assert decision.score.model_evidence == 100.0

    assert decision.score.heuristic_raw_score == 0.0

    assert decision.action == "MANUAL_REVIEW"


def test_restriction_requires_corroborating_rules() -> None:
    engine = build_engine(probability=0.95)

    record = build_record(
        returns_30d=5,
        linked_accounts_30d=5,
    )

    decision = engine.decide(
        record=record,
        manual_review_threshold=47.20,
    )

    assert decision.score.heuristic_raw_score >= 25

    assert decision.score.hybrid_score >= 70

    assert decision.action == "RESTRICT"


def test_invalid_hybrid_weights_are_rejected() -> None:
    model = FixedProbabilityModel(fraud_probability=0.10)

    heuristics = HeuristicEngine.from_yaml(POLICY_PATH)

    with pytest.raises(
        ValueError,
        match="weights must sum to one",
    ):
        HybridDecisionEngine(
            model=model,
            heuristic_engine=heuristics,
            model_reference_threshold=0.1303,
            model_weight=0.80,
            heuristic_weight=0.30,
        )
