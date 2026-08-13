from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_SOURCE_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}


SERVICE_STOCK_CODES = {
    "POST",
    "D",
    "DOT",
    "M",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "S",
    "C2",
}


def validate_source_schema(frame: pd.DataFrame) -> None:
    """Confirm that the UCI source contains the expected fields."""

    missing_columns = REQUIRED_SOURCE_COLUMNS - set(frame.columns)

    if missing_columns:
        raise ValueError(f"Source dataset is missing columns: {sorted(missing_columns)}")


def clean_line_items(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean the UCI line-item data without creating a fraud label."""

    validate_source_schema(frame)

    cleaned = frame.copy()

    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str).str.strip().str.upper()

    cleaned["StockCode"] = cleaned["StockCode"].astype(str).str.strip().str.upper()

    cleaned["Description"] = cleaned["Description"].fillna("UNKNOWN").astype(str).str.strip()

    cleaned["Country"] = cleaned["Country"].fillna("UNKNOWN").astype(str).str.strip()

    cleaned["InvoiceDate"] = pd.to_datetime(
        cleaned["InvoiceDate"],
        errors="coerce",
    )

    cleaned["Quantity"] = pd.to_numeric(
        cleaned["Quantity"],
        errors="coerce",
    )

    cleaned["UnitPrice"] = pd.to_numeric(
        cleaned["UnitPrice"],
        errors="coerce",
    )

    cleaned["is_cancellation"] = cleaned["InvoiceNo"].str.startswith("C")

    cleaned["is_missing_customer"] = cleaned["CustomerID"].isna()

    cleaned["is_service_line"] = cleaned["StockCode"].isin(SERVICE_STOCK_CODES)

    cleaned["is_discount_line"] = cleaned["StockCode"].eq("D")

    cleaned["quantity_sign_mismatch"] = (cleaned["is_cancellation"] & (cleaned["Quantity"] > 0)) | (
        ~cleaned["is_cancellation"] & (cleaned["Quantity"] < 0)
    )

    cleaned["absolute_quantity"] = cleaned["Quantity"].abs()

    cleaned["absolute_line_value"] = cleaned["absolute_quantity"] * cleaned["UnitPrice"].clip(
        lower=0
    )

    valid_rows = (
        cleaned["InvoiceDate"].notna()
        & cleaned["Quantity"].notna()
        & cleaned["UnitPrice"].notna()
        & cleaned["InvoiceNo"].ne("")
        & cleaned["Quantity"].ne(0)
        & cleaned["UnitPrice"].ge(0)
    )

    return cleaned.loc[valid_rows].reset_index(drop=True)


def aggregate_invoice_events(
    line_items: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate line items into one record per invoice event."""

    events = line_items.groupby(
        "InvoiceNo",
        as_index=False,
        sort=False,
    ).agg(
        event_time=("InvoiceDate", "min"),
        customer_id=("CustomerID", "first"),
        country=("Country", "first"),
        is_cancellation=("is_cancellation", "max"),
        missing_customer_id=("is_missing_customer", "max"),
        line_count=("StockCode", "size"),
        unique_skus=("StockCode", "nunique"),
        total_units=("absolute_quantity", "sum"),
        gross_value=("absolute_line_value", "sum"),
        mean_unit_price=("UnitPrice", "mean"),
        max_unit_price=("UnitPrice", "max"),
        service_line_count=("is_service_line", "sum"),
        discount_line_count=("is_discount_line", "sum"),
        quantity_sign_mismatch_count=(
            "quantity_sign_mismatch",
            "sum",
        ),
    )

    events["event_type"] = np.where(
        events["is_cancellation"],
        "CANCELLATION",
        "PURCHASE",
    )

    events["service_line_ratio"] = events["service_line_count"] / events["line_count"].clip(lower=1)

    events["average_item_value"] = events["gross_value"] / events["total_units"].clip(lower=1)

    events["customer_key"] = np.where(
        events["customer_id"].notna(),
        "CUSTOMER_" + events["customer_id"].astype("Int64").astype(str),
        "ANONYMOUS_" + events["InvoiceNo"],
    )

    events = events.sort_values(
        ["event_time", "InvoiceNo"],
    ).reset_index(drop=True)

    return events


def add_customer_history_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Add leakage-safe historical features.

    Every historical value excludes the current event.
    """

    enriched = events.copy()

    enriched["purchase_event"] = (~enriched["is_cancellation"]).astype(int)

    enriched["cancellation_event"] = (enriched["is_cancellation"]).astype(int)

    enriched["purchase_value"] = np.where(
        enriched["is_cancellation"],
        0.0,
        enriched["gross_value"],
    )

    enriched["cancellation_value"] = np.where(
        enriched["is_cancellation"],
        enriched["gross_value"],
        0.0,
    )

    grouped = enriched.groupby(
        "customer_key",
        sort=False,
    )

    enriched["previous_event_count"] = grouped.cumcount()

    enriched["previous_purchase_count"] = (
        grouped["purchase_event"].cumsum() - enriched["purchase_event"]
    )

    enriched["previous_cancellation_count"] = (
        grouped["cancellation_event"].cumsum() - enriched["cancellation_event"]
    )

    enriched["previous_purchase_value"] = (
        grouped["purchase_value"].cumsum() - enriched["purchase_value"]
    )

    enriched["previous_cancellation_value"] = (
        grouped["cancellation_value"].cumsum() - enriched["cancellation_value"]
    )

    enriched["previous_event_time"] = grouped["event_time"].shift(1)

    enriched["first_observed_event_time"] = grouped["event_time"].transform("min")

    enriched["hours_since_previous_event"] = (
        (enriched["event_time"] - enriched["previous_event_time"]).dt.total_seconds().div(3600)
    )

    enriched["customer_tenure_days"] = (
        (enriched["event_time"] - enriched["first_observed_event_time"])
        .dt.total_seconds()
        .div(86_400)
    )

    enriched["historical_cancellation_rate"] = (
        enriched["previous_cancellation_count"]
        / enriched["previous_event_count"].replace(0, np.nan)
    ).fillna(0.0)

    enriched["historical_cancel_value_ratio"] = (
        enriched["previous_cancellation_value"]
        / enriched["previous_purchase_value"].replace(0, np.nan)
    ).fillna(0.0)

    enriched["hours_since_previous_event"] = enriched["hours_since_previous_event"].fillna(-1.0)

    enriched["customer_tenure_days"] = enriched["customer_tenure_days"].fillna(0.0)

    enriched = enriched.drop(
        columns=[
            "purchase_event",
            "cancellation_event",
            "purchase_value",
            "cancellation_value",
            "previous_event_time",
            "first_observed_event_time",
        ]
    )

    return enriched


def build_invoice_feature_table(
    source_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Execute the complete real-data feature pipeline."""

    line_items = clean_line_items(source_frame)
    events = aggregate_invoice_events(line_items)
    events = add_customer_history_features(events)

    if events["InvoiceNo"].duplicated().any():
        raise ValueError("Invoice feature table contains duplicate InvoiceNo values.")

    if not events["event_time"].is_monotonic_increasing:
        raise ValueError("Invoice events are not ordered chronologically.")

    return events
