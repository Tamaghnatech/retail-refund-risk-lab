from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from refund_fraud.api import app


@pytest.fixture(scope="module")
def client() -> Generator[
    TestClient,
    None,
    None,
]:
    """Run the application with its real lifespan and artifacts."""

    with TestClient(app) as test_client:
        yield test_client


def build_low_risk_payload(
    **overrides,
) -> dict:
    """Create one complete refund-scoring request."""

    payload = {
        "event_id": "TEST-EVENT-001",
        "gross_value": 89.00,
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
    }

    payload.update(overrides)

    return payload


def test_health_is_independent_of_model_readiness(
    client: TestClient,
) -> None:
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {"status": "UP"}


def test_runtime_is_ready(
    client: TestClient,
) -> None:
    response = client.get("/ready")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "READY"
    assert body["model_loaded"] is True
    assert body["policy_loaded"] is True

    assert body["model_version"].startswith("xgboost-")

    assert body["policy_version"] == ("1.0.0")


def test_exact_reversal_is_protected(
    client: TestClient,
) -> None:
    payload = build_low_risk_payload(
        event_id="C581484-API-TEST",
        gross_value=168_469.60,
        line_count=1,
        unique_skus=1,
        total_units=80_995,
        previous_purchase_count=2,
        exact_reversal_ratio=1.0,
        matched_line_ratio=1.0,
        matched_quantity_ratio=1.0,
        matched_value_ratio=1.0,
        median_days_since_purchase=0.0083,
        customer_tenure_days=30.0,
        hours_since_previous_event=0.2,
        return_channel="MAIL",
    )

    response = client.post(
        "/v1/score",
        headers={"X-Request-ID": ("test-exact-reversal-001")},
        json=payload,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["request_id"] == ("test-exact-reversal-001")

    assert body["decision"] == "APPROVE"
    assert body["hard_block"] is False

    assert body["scores"]["heuristic_raw_score"] == -30.0

    assert body["scores"]["hybrid_score"] == 0.0

    assert "EXACT_REVERSAL_PROTECTION" in body["triggered_rules"]


def test_hard_block_overrides_hybrid_threshold(
    client: TestClient,
) -> None:
    payload = build_low_risk_payload(
        event_id="HARD-BLOCK-API-TEST",
        gross_value=185.00,
        line_count=1,
        unique_skus=1,
        total_units=1,
        previous_purchase_count=4,
        matched_line_ratio=0.0,
        matched_quantity_ratio=0.0,
        matched_value_ratio=0.0,
        exact_reversal_ratio=0.0,
        median_days_since_purchase=-1,
        customer_tenure_days=180.0,
        identity_mismatch=1,
        condition_mismatch=1,
    )

    response = client.post(
        "/v1/score",
        json=payload,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["decision"] == "RESTRICT"
    assert body["hard_block"] is True

    assert body["scores"]["heuristic_raw_score"] == 130.0

    assert body["scores"]["hybrid_score"] < 70.0

    expected_rules = {
        "IDENTITY_AND_CONDITION_MISMATCH",
        "POSSIBLE_ITEM_SWITCH",
        "UNLINKED_PRODUCT_RETURN",
    }

    assert expected_rules.issubset(set(body["triggered_rules"]))


def test_invalid_request_is_rejected(
    client: TestClient,
) -> None:
    payload = build_low_risk_payload(
        gross_value=-10.0,
    )

    response = client.post(
        "/v1/score",
        json=payload,
    )

    assert response.status_code == 422


def test_unknown_fields_are_rejected(
    client: TestClient,
) -> None:
    payload = build_low_risk_payload()

    payload["customer_email"] = "should-not-enter-model@example.com"

    response = client.post(
        "/v1/score",
        json=payload,
    )

    assert response.status_code == 422
