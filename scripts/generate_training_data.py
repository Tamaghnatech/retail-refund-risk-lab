from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))


from refund_fraud.simulation import (
    create_data_manifest,
    generate_semi_synthetic_training_data,
)

RETURN_REQUESTS_PATH = PROJECT_ROOT / "data" / "processed" / "return_requests.csv"

TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "refund_fraud_training.csv"

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "refund_fraud_manifest.json"

SEED = 42


def print_training_profile(
    training_data: pd.DataFrame,
) -> None:
    fraud = training_data.loc[training_data["is_synthetic_fraud"].eq(1)]

    legitimate = training_data.loc[training_data["is_synthetic_fraud"].eq(0)]

    print("\nSEMI-SYNTHETIC TRAINING PROFILE")
    print("=" * 65)
    print(f"Total records:       {len(training_data):,}")
    print(f"Legitimate records:  {len(legitimate):,}")
    print(f"Synthetic fraud:     {len(fraud):,}")
    print(f"Synthetic fraud rate: {training_data['is_synthetic_fraud'].mean():.2%}")
    print(f"Simulation seed:     {SEED}")

    print("\nSYNTHETIC FRAUD SCENARIOS")
    print("=" * 65)

    scenario_summary = (
        fraud["synthetic_scenario"].value_counts().rename_axis("scenario").to_frame("records")
    )

    scenario_summary["share"] = scenario_summary["records"] / max(len(fraud), 1)

    print(scenario_summary.to_string())

    print("\nOBSERVABLE SIGNAL RATES")
    print("=" * 65)

    signal_columns = [
        "receipt_present",
        "identity_mismatch",
        "condition_mismatch",
        "linked_accounts_30d",
        "returns_30d",
        "delivery_scan_consistent",
    ]

    signal_summary = training_data.groupby("is_synthetic_fraud")[signal_columns].mean()

    signal_summary.index = [
        "LEGITIMATE",
        "SYNTHETIC_FRAUD",
    ]

    print(signal_summary.to_string())

    print("\nLINKAGE BY LABEL")
    print("=" * 65)

    linkage_summary = training_data.groupby("is_synthetic_fraud")[
        [
            "matched_value_ratio",
            "exact_reversal_ratio",
            "historical_cancellation_rate",
            "gross_value",
        ]
    ].mean()

    linkage_summary.index = [
        "LEGITIMATE",
        "SYNTHETIC_FRAUD",
    ]

    print(linkage_summary.to_string())

    print("\nIMPORTANT")
    print("=" * 65)
    print("Fraud outcomes and operational context are synthetic.")
    print(
        "Purchase, cancellation, customer-history and linkage "
        "features originate from UCI retail transactions."
    )


def main() -> None:
    if not RETURN_REQUESTS_PATH.exists():
        raise FileNotFoundError("Run scripts/build_return_links.py first.")

    requests = pd.read_csv(
        RETURN_REQUESTS_PATH,
        parse_dates=["event_time"],
    )

    training_data = generate_semi_synthetic_training_data(
        requests=requests,
        seed=SEED,
    )

    training_data.to_csv(
        TRAINING_DATA_PATH,
        index=False,
    )

    create_data_manifest(
        training_data=training_data,
        destination=MANIFEST_PATH,
        seed=SEED,
    )

    print(f"Saved: {TRAINING_DATA_PATH}")
    print(f"Saved: {MANIFEST_PATH}")

    print_training_profile(training_data)


if __name__ == "__main__":
    main()
