from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))


from refund_fraud.features import build_invoice_feature_table

SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"

EVENTS_PATH = PROJECT_ROOT / "data" / "processed" / "invoice_events.csv"

CANCELLATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "cancellation_events.csv"


def print_profile(events: pd.DataFrame) -> None:
    cancellations = events.loc[events["is_cancellation"]].copy()

    purchases = events.loc[~events["is_cancellation"]].copy()

    identified_cancellations = cancellations.loc[~cancellations["missing_customer_id"]]

    repeat_cancellations = identified_cancellations.loc[
        identified_cancellations["previous_cancellation_count"] > 0
    ]

    print("\nEVENT-LEVEL PROFILE")
    print("=" * 65)
    print(f"Total invoice events:          {len(events):,}")
    print(f"Purchase events:               {len(purchases):,}")
    print(f"Cancellation events:           {len(cancellations):,}")
    print(f"Event cancellation rate:      {events['is_cancellation'].mean():.2%}")
    print(f"Events without CustomerID:     {events['missing_customer_id'].sum():,}")
    print(f"Median purchase value:         £{purchases['gross_value'].median():,.2f}")
    print(f"Median cancellation value:     £{cancellations['gross_value'].median():,.2f}")
    print(f"Maximum cancellation value:    £{cancellations['gross_value'].max():,.2f}")
    print(f"Repeat-cancellation customers: {repeat_cancellations['customer_key'].nunique():,}")

    print("\nCANCELLATION VALUE QUANTILES")
    print("=" * 65)

    quantiles = cancellations["gross_value"].quantile([0.50, 0.75, 0.90, 0.95, 0.99])

    for percentile, value in quantiles.items():
        print(f"P{int(percentile * 100):02d}: £{value:,.2f}")

    print("\nTOP CANCELLATION COUNTRIES")
    print("=" * 65)

    country_summary = (
        cancellations.groupby("country")
        .agg(
            cancellation_events=("InvoiceNo", "count"),
            cancellation_value=("gross_value", "sum"),
        )
        .sort_values(
            "cancellation_events",
            ascending=False,
        )
        .head(10)
    )

    print(country_summary.to_string())

    print("\nIMPORTANT")
    print("=" * 65)
    print("These are real observed cancellations from UCI Online Retail.")
    print("They are behavioral events, not confirmed instances of fraud.")


def main() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            "The source dataset was not found. Run scripts/download_data.py first."
        )

    EVENTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Reading source data: {SOURCE_PATH}")

    source_frame = pd.read_excel(
        SOURCE_PATH,
        engine="openpyxl",
    )

    print("Building event-level feature table...")

    events = build_invoice_feature_table(
        source_frame,
    )

    cancellations = events.loc[events["is_cancellation"]].copy()

    events.to_csv(
        EVENTS_PATH,
        index=False,
    )

    cancellations.to_csv(
        CANCELLATIONS_PATH,
        index=False,
    )

    print(f"Saved: {EVENTS_PATH}")
    print(f"Saved: {CANCELLATIONS_PATH}")

    print_profile(events)


if __name__ == "__main__":
    main()
