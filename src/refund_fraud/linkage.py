from __future__ import annotations

import numpy as np
import pandas as pd

from refund_fraud.features import clean_line_items


def build_line_level_links(
    source_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Match product cancellation lines to prior purchases.

    Matching uses:
    - the same identified customer;
    - the same SKU;
    - the closest earlier purchase.

    This is purchase attribution, not a fraud determination.
    """

    lines = clean_line_items(source_frame)

    purchases = lines.loc[
        (~lines["is_cancellation"])
        & (~lines["is_service_line"])
        & (~lines["is_missing_customer"])
        & (lines["Quantity"] > 0)
    ].copy()

    cancellations = lines.loc[
        lines["is_cancellation"]
        & (~lines["is_service_line"])
        & (~lines["is_missing_customer"])
        & (lines["Quantity"] < 0)
    ].copy()

    purchases["customer_id"] = purchases["CustomerID"].astype("int64")

    cancellations["customer_id"] = cancellations["CustomerID"].astype("int64")

    purchase_columns = purchases[
        [
            "InvoiceNo",
            "InvoiceDate",
            "customer_id",
            "StockCode",
            "Quantity",
            "UnitPrice",
        ]
    ].rename(
        columns={
            "InvoiceNo": "original_invoice_no",
            "InvoiceDate": "purchase_time",
            "StockCode": "stock_code",
            "Quantity": "original_quantity",
            "UnitPrice": "original_unit_price",
        }
    )

    cancellation_columns = cancellations[
        [
            "InvoiceNo",
            "InvoiceDate",
            "customer_id",
            "Country",
            "StockCode",
            "Description",
            "Quantity",
            "UnitPrice",
        ]
    ].rename(
        columns={
            "InvoiceNo": "cancellation_invoice_no",
            "InvoiceDate": "cancellation_time",
            "Country": "country",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "cancellation_quantity",
            "UnitPrice": "cancellation_unit_price",
        }
    )

    purchase_columns["original_quantity"] = purchase_columns["original_quantity"].abs()

    cancellation_columns["cancellation_quantity"] = cancellation_columns[
        "cancellation_quantity"
    ].abs()

    purchase_columns = purchase_columns.sort_values("purchase_time").reset_index(drop=True)

    cancellation_columns = cancellation_columns.sort_values("cancellation_time").reset_index(
        drop=True
    )

    linked = pd.merge_asof(
        cancellation_columns,
        purchase_columns,
        left_on="cancellation_time",
        right_on="purchase_time",
        by=["customer_id", "stock_code"],
        direction="backward",
        allow_exact_matches=False,
    )

    linked["has_purchase_match"] = linked["original_invoice_no"].notna()

    linked["cancellation_line_value"] = (
        linked["cancellation_quantity"] * linked["cancellation_unit_price"]
    )

    linked["matched_quantity"] = np.where(
        linked["has_purchase_match"],
        np.minimum(
            linked["cancellation_quantity"],
            linked["original_quantity"].fillna(0),
        ),
        0,
    )

    linked["quantity_coverage_ratio"] = linked["matched_quantity"] / linked[
        "cancellation_quantity"
    ].clip(lower=1)

    linked["price_difference_ratio"] = np.where(
        linked["has_purchase_match"],
        (linked["cancellation_unit_price"] - linked["original_unit_price"]).abs()
        / linked["original_unit_price"].clip(lower=0.01),
        np.nan,
    )

    linked["days_since_purchase"] = (
        (linked["cancellation_time"] - linked["purchase_time"]).dt.total_seconds().div(86_400)
    )

    linked["is_exact_reversal"] = (
        linked["has_purchase_match"]
        & linked["quantity_coverage_ratio"].eq(1.0)
        & linked["price_difference_ratio"].le(0.001)
        & linked["cancellation_quantity"].eq(linked["original_quantity"])
    )

    linked["high_confidence_match"] = (
        linked["has_purchase_match"]
        & linked["quantity_coverage_ratio"].eq(1.0)
        & linked["price_difference_ratio"].le(0.01)
    )

    linked["match_quality"] = np.select(
        [
            linked["is_exact_reversal"],
            linked["high_confidence_match"],
            (linked["has_purchase_match"] & linked["price_difference_ratio"].le(0.10)),
            linked["has_purchase_match"],
        ],
        [
            "EXACT_REVERSAL",
            "HIGH",
            "MEDIUM",
            "LOW",
        ],
        default="UNMATCHED",
    )

    return linked


def aggregate_linkage_features(
    links: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate line-level purchase matches by cancellation invoice."""

    working = links.copy()

    working["matched_line"] = working["has_purchase_match"].astype(int)

    working["exact_reversal_line"] = working["is_exact_reversal"].astype(int)

    working["high_confidence_line"] = working["high_confidence_match"].astype(int)

    working["matched_value"] = np.where(
        working["has_purchase_match"],
        working["cancellation_line_value"],
        0.0,
    )

    aggregated = working.groupby(
        "cancellation_invoice_no",
        as_index=False,
    ).agg(
        product_cancellation_lines=(
            "stock_code",
            "size",
        ),
        product_cancellation_units=(
            "cancellation_quantity",
            "sum",
        ),
        product_cancellation_value=(
            "cancellation_line_value",
            "sum",
        ),
        matched_line_count=(
            "matched_line",
            "sum",
        ),
        matched_quantity=(
            "matched_quantity",
            "sum",
        ),
        matched_value=(
            "matched_value",
            "sum",
        ),
        exact_reversal_line_count=(
            "exact_reversal_line",
            "sum",
        ),
        high_confidence_line_count=(
            "high_confidence_line",
            "sum",
        ),
        original_purchase_count=(
            "original_invoice_no",
            "nunique",
        ),
        median_days_since_purchase=(
            "days_since_purchase",
            "median",
        ),
        maximum_days_since_purchase=(
            "days_since_purchase",
            "max",
        ),
        median_price_difference_ratio=(
            "price_difference_ratio",
            "median",
        ),
    )

    aggregated["matched_line_ratio"] = aggregated["matched_line_count"] / aggregated[
        "product_cancellation_lines"
    ].clip(lower=1)

    aggregated["matched_quantity_ratio"] = aggregated["matched_quantity"] / aggregated[
        "product_cancellation_units"
    ].clip(lower=1)

    aggregated["matched_value_ratio"] = aggregated["matched_value"] / aggregated[
        "product_cancellation_value"
    ].clip(lower=0.01)

    aggregated["exact_reversal_ratio"] = aggregated["exact_reversal_line_count"] / aggregated[
        "product_cancellation_lines"
    ].clip(lower=1)

    aggregated["high_confidence_ratio"] = aggregated["high_confidence_line_count"] / aggregated[
        "product_cancellation_lines"
    ].clip(lower=1)

    return aggregated


def build_return_request_table(
    source_frame: pd.DataFrame,
    cancellation_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create cancellation requests enriched with purchase attribution."""

    line_links = build_line_level_links(source_frame)
    linkage = aggregate_linkage_features(line_links)

    requests = cancellation_events.merge(
        linkage,
        how="left",
        left_on="InvoiceNo",
        right_on="cancellation_invoice_no",
    )

    zero_fill_columns = [
        "product_cancellation_lines",
        "product_cancellation_units",
        "product_cancellation_value",
        "matched_line_count",
        "matched_quantity",
        "matched_value",
        "exact_reversal_line_count",
        "high_confidence_line_count",
        "original_purchase_count",
        "matched_line_ratio",
        "matched_quantity_ratio",
        "matched_value_ratio",
        "exact_reversal_ratio",
        "high_confidence_ratio",
    ]

    requests[zero_fill_columns] = requests[zero_fill_columns].fillna(0)

    requests["median_days_since_purchase"] = requests["median_days_since_purchase"].fillna(-1)

    requests["maximum_days_since_purchase"] = requests["maximum_days_since_purchase"].fillna(-1)

    requests["median_price_difference_ratio"] = requests["median_price_difference_ratio"].fillna(-1)

    service_only = requests["service_line_ratio"].eq(1.0)
    anonymous = requests["missing_customer_id"]
    exact_reversal = requests["exact_reversal_ratio"].eq(1.0)
    strongly_linked = requests["matched_value_ratio"].ge(0.80)
    partially_linked = requests["matched_value_ratio"].gt(0)

    requests["linkage_status"] = np.select(
        [
            service_only,
            anonymous,
            exact_reversal,
            strongly_linked,
            partially_linked,
        ],
        [
            "SERVICE_ONLY",
            "ANONYMOUS",
            "EXACT_REVERSAL",
            "STRONGLY_LINKED",
            "PARTIALLY_LINKED",
        ],
        default="UNLINKED",
    )

    requests["eligible_for_refund_model"] = (
        (~service_only) & (~anonymous) & requests["product_cancellation_lines"].gt(0)
    )

    requests = requests.drop(columns=["cancellation_invoice_no"])

    return line_links, requests
