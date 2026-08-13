from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"

CANCELLATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "cancellation_events.csv"


def print_segment(
    name: str,
    frame: pd.DataFrame,
    total_value: float,
) -> None:
    event_share = len(frame) / max(len(cancellations), 1)
    value = frame["gross_value"].sum()
    value_share = value / max(total_value, 1)

    print(f"\n{name}")
    print("-" * 65)
    print(f"Events:      {len(frame):,}")
    print(f"Event share: {event_share:.2%}")
    print(f"Value:       £{value:,.2f}")
    print(f"Value share: {value_share:.2%}")


if not CANCELLATIONS_PATH.exists():
    raise FileNotFoundError("Run scripts/build_dataset.py before this inspection.")


cancellations = pd.read_csv(
    CANCELLATIONS_PATH,
    parse_dates=["event_time"],
)

total_cancellation_value = cancellations["gross_value"].sum()

service_only = cancellations.loc[cancellations["service_line_ratio"].eq(1.0)]

contains_service = cancellations.loc[cancellations["service_line_count"].gt(0)]

product_only = cancellations.loc[cancellations["service_line_count"].eq(0)]

missing_customer = cancellations.loc[cancellations["missing_customer_id"]]

identified_customer = cancellations.loc[~cancellations["missing_customer_id"]]

repeat_cancellation = cancellations.loc[cancellations["previous_cancellation_count"].gt(0)]

p99 = cancellations["gross_value"].quantile(0.99)

extreme_value = cancellations.loc[cancellations["gross_value"].ge(p99)]


print("\nCANCELLATION SEGMENT ANALYSIS")
print("=" * 65)
print(f"Total cancellation events:  {len(cancellations):,}")
print(f"Total cancellation value:   £{total_cancellation_value:,.2f}")
print(f"P99 threshold:              £{p99:,.2f}")

print_segment(
    "SERVICE-ONLY CANCELLATIONS",
    service_only,
    total_cancellation_value,
)

print_segment(
    "CANCELLATIONS CONTAINING SERVICE LINES",
    contains_service,
    total_cancellation_value,
)

print_segment(
    "PRODUCT-ONLY CANCELLATIONS",
    product_only,
    total_cancellation_value,
)

print_segment(
    "CANCELLATIONS WITHOUT CUSTOMER ID",
    missing_customer,
    total_cancellation_value,
)

print_segment(
    "CANCELLATIONS WITH CUSTOMER ID",
    identified_customer,
    total_cancellation_value,
)

print_segment(
    "EVENTS WITH PREVIOUS CANCELLATIONS",
    repeat_cancellation,
    total_cancellation_value,
)

print_segment(
    "P99 EXTREME-VALUE EVENTS",
    extreme_value,
    total_cancellation_value,
)


display_columns = [
    "InvoiceNo",
    "event_time",
    "customer_id",
    "country",
    "gross_value",
    "line_count",
    "unique_skus",
    "total_units",
    "service_line_count",
    "discount_line_count",
    "quantity_sign_mismatch_count",
    "previous_purchase_count",
    "previous_cancellation_count",
    "historical_cancellation_rate",
]


print("\nTOP 15 CANCELLATIONS BY VALUE")
print("=" * 65)

top_cancellations = cancellations.sort_values(
    "gross_value",
    ascending=False,
).head(15)

print(top_cancellations[display_columns].to_string(index=False))


largest_invoice = top_cancellations.iloc[0]["InvoiceNo"]

source = pd.read_excel(
    SOURCE_PATH,
    engine="openpyxl",
)

source["InvoiceNo"] = source["InvoiceNo"].astype(str).str.strip().str.upper()

largest_invoice_lines = source.loc[source["InvoiceNo"].eq(largest_invoice)].copy()

largest_invoice_lines["absolute_value"] = (
    largest_invoice_lines["Quantity"].abs() * largest_invoice_lines["UnitPrice"]
)


print("\nRAW LINES FOR LARGEST CANCELLATION")
print("=" * 65)
print(f"Invoice: {largest_invoice}")

raw_columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "UnitPrice",
    "absolute_value",
    "CustomerID",
    "Country",
    "InvoiceDate",
]

print(largest_invoice_lines[raw_columns].to_string(index=False))


print("\nMODELLING WARNING")
print("=" * 65)
print("High-value events and repeat cancellations are risk signals, not proof of fraud.")
print("Service charges, discounts and accounting adjustments may require separate treatment.")
