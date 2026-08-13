from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))


from refund_fraud.linkage import build_return_request_table

SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"

CANCELLATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "cancellation_events.csv"

LINE_LINKS_PATH = PROJECT_ROOT / "data" / "processed" / "cancellation_line_links.csv"

RETURN_REQUESTS_PATH = PROJECT_ROOT / "data" / "processed" / "return_requests.csv"


def print_linkage_profile(
    line_links: pd.DataFrame,
    requests: pd.DataFrame,
) -> None:
    print("\nPURCHASE LINKAGE PROFILE")
    print("=" * 65)
    print(f"Product cancellation lines: {len(line_links):,}")
    print(f"Lines with purchase match:  {line_links['has_purchase_match'].sum():,}")
    print(f"Line match rate:            {line_links['has_purchase_match'].mean():.2%}")
    print(f"Exact reversal lines:       {line_links['is_exact_reversal'].sum():,}")
    print(f"High-confidence matches:    {line_links['high_confidence_match'].sum():,}")
    print(f"Eligible refund requests:   {requests['eligible_for_refund_model'].sum():,}")

    print("\nREQUEST LINKAGE STATUS")
    print("=" * 65)

    status_summary = (
        requests["linkage_status"].value_counts().rename_axis("status").to_frame("events")
    )

    status_summary["share"] = status_summary["events"] / len(requests)

    print(status_summary.to_string())

    print("\nTOP CANCELLATION LINK")
    print("=" * 65)

    largest = requests.sort_values(
        "gross_value",
        ascending=False,
    ).iloc[0]

    fields = [
        "InvoiceNo",
        "customer_id",
        "gross_value",
        "product_cancellation_units",
        "matched_quantity",
        "matched_quantity_ratio",
        "matched_value_ratio",
        "exact_reversal_ratio",
        "original_purchase_count",
        "median_days_since_purchase",
        "linkage_status",
        "eligible_for_refund_model",
    ]

    for field in fields:
        print(f"{field:<32} {largest[field]}")

    print("\nIMPORTANT")
    print("=" * 65)
    print(
        "Purchase linkage measures whether a cancellation can be attributed to an earlier purchase."
    )
    print("An unmatched or partially matched event is a review signal, not proof of fraud.")


def main() -> None:
    print("Reading real source transactions...")

    source = pd.read_excel(
        SOURCE_PATH,
        engine="openpyxl",
    )

    cancellations = pd.read_csv(
        CANCELLATIONS_PATH,
        parse_dates=["event_time"],
    )

    print("Matching cancellation lines to prior purchases...")

    line_links, requests = build_return_request_table(
        source,
        cancellations,
    )

    line_links.to_csv(
        LINE_LINKS_PATH,
        index=False,
    )

    requests.to_csv(
        RETURN_REQUESTS_PATH,
        index=False,
    )

    print(f"Saved: {LINE_LINKS_PATH}")
    print(f"Saved: {RETURN_REQUESTS_PATH}")

    print_linkage_profile(
        line_links,
        requests,
    )


if __name__ == "__main__":
    main()
