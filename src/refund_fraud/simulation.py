from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REAL_MODEL_FEATURES = [
    "log_refund_amount",
    "line_count",
    "unique_skus",
    "total_units",
    "previous_purchase_count",
    "previous_cancellation_count",
    "historical_cancellation_rate",
    "historical_cancel_value_ratio",
    "matched_line_ratio",
    "matched_quantity_ratio",
    "matched_value_ratio",
    "exact_reversal_ratio",
    "median_days_since_purchase",
    "customer_tenure_days",
    "hours_since_previous_event",
]

SYNTHETIC_MODEL_FEATURES = [
    "receipt_present",
    "identity_mismatch",
    "condition_mismatch",
    "linked_accounts_30d",
    "returns_30d",
    "delivery_scan_consistent",
    "return_channel",
]

MODEL_FEATURES = REAL_MODEL_FEATURES + SYNTHETIC_MODEL_FEATURES

CATEGORICAL_FEATURES = [
    "return_channel",
]

NUMERIC_FEATURES = [feature for feature in MODEL_FEATURES if feature not in CATEGORICAL_FEATURES]


def sigmoid(
    values: np.ndarray,
) -> np.ndarray:
    """Convert arbitrary scores into probabilities."""

    clipped = np.clip(
        values,
        -20,
        20,
    )

    return 1 / (1 + np.exp(-clipped))


def generate_semi_synthetic_training_data(
    requests: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a reproducible fraud-training benchmark.

    Real retail behaviour comes from UCI Online Retail.

    Fraud outcomes and operational signals are simulated because
    the source data contains cancellations but no confirmed fraud labels.
    """

    eligible = requests.loc[requests["eligible_for_refund_model"]].copy()

    eligible = eligible.sort_values(
        [
            "event_time",
            "InvoiceNo",
        ]
    ).reset_index(drop=True)

    if eligible.empty:
        raise ValueError("No eligible refund requests were found.")

    random = np.random.default_rng(seed)

    eligible["log_refund_amount"] = np.log1p(eligible["gross_value"].clip(lower=0))

    amount_mean = float(eligible["log_refund_amount"].mean())

    amount_standard_deviation = max(
        float(eligible["log_refund_amount"].std()),
        0.01,
    )

    amount_z_score = (eligible["log_refund_amount"] - amount_mean) / amount_standard_deviation

    unlinked_signal = eligible["matched_value_ratio"].lt(0.20).astype(float)

    partial_match_signal = (
        eligible["matched_value_ratio"]
        .between(
            0.20,
            0.79,
            inclusive="both",
        )
        .astype(float)
    )

    repeat_signal = eligible["historical_cancellation_rate"].gt(0.30).astype(float)

    value_signal = amount_z_score.clip(lower=0)

    exact_reversal_signal = eligible["exact_reversal_ratio"].eq(1.0).astype(float)

    latent_log_odds = (
        -3.55
        + 1.10 * unlinked_signal
        + 0.55 * partial_match_signal
        + 0.65 * repeat_signal
        + 0.30 * value_signal
        - 0.70 * exact_reversal_signal
        + random.normal(
            0,
            0.30,
            len(eligible),
        )
    )

    synthetic_fraud_probability = sigmoid(latent_log_odds)

    eligible["synthetic_fraud_probability"] = synthetic_fraud_probability

    eligible["is_synthetic_fraud"] = (
        random.random(len(eligible)) < synthetic_fraud_probability
    ).astype(int)

    fraud = eligible["is_synthetic_fraud"].to_numpy()

    fraud_scenarios = np.array(
        [
            "IDENTITY_ABUSE",
            "ITEM_SWITCH",
            "RECEIPT_ABUSE",
            "RETURN_VELOCITY",
            "POLICY_GAMING",
        ]
    )

    scenario_probabilities = np.array(
        [
            0.20,
            0.25,
            0.18,
            0.22,
            0.15,
        ]
    )

    eligible["synthetic_scenario"] = "NONE"

    fraud_indices = np.flatnonzero(fraud == 1)

    if len(fraud_indices) > 0:
        eligible.loc[
            fraud_indices,
            "synthetic_scenario",
        ] = random.choice(
            fraud_scenarios,
            size=len(fraud_indices),
            p=scenario_probabilities,
        )

    scenario = eligible["synthetic_scenario"]

    receipt_missing_probability = np.where(
        fraud == 1,
        0.38,
        0.06,
    )

    receipt_missing_probability = np.where(
        scenario.eq("RECEIPT_ABUSE"),
        0.82,
        receipt_missing_probability,
    )

    eligible["receipt_present"] = (
        random.random(len(eligible)) >= receipt_missing_probability
    ).astype(int)

    identity_probability = np.where(
        fraud == 1,
        0.24,
        0.008,
    )

    identity_probability = np.where(
        scenario.eq("IDENTITY_ABUSE"),
        0.78,
        identity_probability,
    )

    eligible["identity_mismatch"] = (random.random(len(eligible)) < identity_probability).astype(
        int
    )

    condition_probability = np.where(
        fraud == 1,
        0.38,
        0.03,
    )

    condition_probability = np.where(
        scenario.eq("ITEM_SWITCH"),
        0.84,
        condition_probability,
    )

    eligible["condition_mismatch"] = (random.random(len(eligible)) < condition_probability).astype(
        int
    )

    linked_account_rate = 0.18 + 1.20 * fraud + 1.80 * scenario.eq("IDENTITY_ABUSE").astype(int)

    eligible["linked_accounts_30d"] = 1 + random.poisson(linked_account_rate)

    return_velocity_rate = (
        0.45
        + 2.10 * fraud
        + 2.30 * scenario.eq("RETURN_VELOCITY").astype(int)
        + 1.20
        * eligible["historical_cancellation_rate"].clip(
            lower=0,
            upper=1,
        )
    )

    eligible["returns_30d"] = random.poisson(return_velocity_rate)

    scan_inconsistency_probability = np.where(
        fraud == 1,
        0.32,
        0.035,
    )

    scan_inconsistency_probability = np.where(
        scenario.eq("POLICY_GAMING"),
        0.62,
        scan_inconsistency_probability,
    )

    eligible["delivery_scan_consistent"] = (
        random.random(len(eligible)) >= scan_inconsistency_probability
    ).astype(int)

    legitimate_channel_probability = [
        0.48,
        0.34,
        0.18,
    ]

    fraud_channel_probability = [
        0.28,
        0.51,
        0.21,
    ]

    channels = np.array(
        [
            "STORE",
            "MAIL",
            "DROP_OFF",
        ]
    )

    eligible["return_channel"] = [
        random.choice(
            channels,
            p=(fraud_channel_probability if label == 1 else legitimate_channel_probability),
        )
        for label in fraud
    ]

    eligible["label_source"] = "SYNTHETIC_SIMULATION"

    eligible["source_dataset"] = "UCI_ONLINE_RETAIL_352"

    eligible["simulation_seed"] = seed

    return eligible


def create_data_manifest(
    training_data: pd.DataFrame,
    destination: str | Path,
    seed: int,
) -> None:
    """Write the provenance contract for the training dataset."""

    manifest = {
        "dataset_name": ("refund_fraud_semi_synthetic_v1"),
        "source_dataset": ("UCI Online Retail, dataset 352"),
        "source_license": "CC BY 4.0",
        "source_doi": "10.24432/C5BW33",
        "rows": len(training_data),
        "simulation_seed": seed,
        "target": "is_synthetic_fraud",
        "target_provenance": (
            "Synthetic probabilistic outcome. Not a real Nordstrom or UCI fraud label."
        ),
        "real_derived_features": (REAL_MODEL_FEATURES),
        "synthetic_features": (SYNTHETIC_MODEL_FEATURES),
        "categorical_features": (CATEGORICAL_FEATURES),
        "numeric_features": (NUMERIC_FEATURES),
        "excluded_from_model": [
            "InvoiceNo",
            "customer_id",
            "customer_key",
            "synthetic_fraud_probability",
            "synthetic_scenario",
            "label_source",
            "source_dataset",
            "simulation_seed",
        ],
    }

    path = Path(destination)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )
