from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from refund_fraud.runtime import load_scoring_runtime
from refund_fraud.schemas import RefundScoreRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIRECTORY = PROJECT_ROOT / "artifacts"
DATA_DIRECTORY = PROJECT_ROOT / "data" / "processed"

MODEL_METRICS_PATH = ARTIFACT_DIRECTORY / "model_metrics.json"

HEURISTIC_METRICS_PATH = ARTIFACT_DIRECTORY / "heuristic_metrics.json"

HYBRID_METRICS_PATH = ARTIFACT_DIRECTORY / "hybrid_metrics.json"

FEATURE_IMPORTANCE_PATH = ARTIFACT_DIRECTORY / "feature_importance.csv"

HYBRID_RESULTS_PATH = ARTIFACT_DIRECTORY / "hybrid_test_results.csv"

TRAINING_DATA_PATH = DATA_DIRECTORY / "refund_fraud_training.csv"

DATA_MANIFEST_PATH = DATA_DIRECTORY / "refund_fraud_manifest.json"

RETURN_REQUESTS_PATH = DATA_DIRECTORY / "return_requests.csv"

SOURCE_LINE_ITEMS = 541_909
SOURCE_INVOICE_EVENTS = 25_898

PAPER = "#f4efe6"
MUTED = "#aaa39a"
RED = "#c51e25"
RED_DARK = "#681014"
PANEL = "#151519"
GRID = "rgba(244,239,230,0.12)"
GREEN = "#55b67a"
AMBER = "#d6a653"
BLUE = "#78a9ff"


st.set_page_config(
    page_title="Refund Risk Control Room",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(
                circle at 88% 5%,
                rgba(197, 30, 37, 0.15),
                transparent 27%
            ),
            #0b0b0d;
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                rgba(197, 30, 37, 0.08),
                transparent 35%
            ),
            #101013;
        border-right: 1px solid rgba(244,239,230,0.12);
    }

    [data-testid="stMetric"] {
        min-height: 132px;
        padding: 22px;
        border: 1px solid rgba(244,239,230,0.14);
        background: rgba(21,21,25,0.86);
    }

    [data-testid="stMetricLabel"] {
        color: #aaa39a;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    [data-testid="stMetricValue"] {
        color: #f4efe6;
        font-family: Georgia, serif;
    }

    h1, h2, h3 {
        font-family: Georgia, "Times New Roman", serif !important;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: clamp(3rem, 7vw, 6.5rem) !important;
        line-height: 0.88 !important;
    }

    h2 {
        margin-top: 1.2rem !important;
    }

    .hero-kicker {
        color: #c51e25;
        font-family: monospace;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
    }

    .hero-copy {
        max-width: 850px;
        color: #aaa39a;
        font-size: 1.05rem;
        line-height: 1.75;
    }

    .disclosure {
        margin: 1.2rem 0 2rem;
        padding: 1rem 1.2rem;
        border-left: 2px solid #c51e25;
        background: rgba(197,30,37,0.06);
        color: #aaa39a;
        font-family: monospace;
        font-size: 0.76rem;
        line-height: 1.7;
    }

    .section-kicker {
        margin-top: 2.5rem;
        color: #c51e25;
        font-family: monospace;
        font-size: 0.68rem;
        letter-spacing: 0.16em;
    }

    .pipeline {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 10px;
        margin: 1.4rem 0 2rem;
    }

    .pipeline-node {
        min-height: 145px;
        padding: 18px;
        border: 1px solid rgba(244,239,230,0.14);
        background: #151519;
    }

    .pipeline-node small {
        color: #c51e25;
        font-family: monospace;
        letter-spacing: 0.1em;
    }

    .pipeline-node strong {
        display: block;
        margin: 28px 0 8px;
        color: #f4efe6;
        font-family: Georgia, serif;
        font-size: 1.15rem;
    }

    .pipeline-node span {
        color: #aaa39a;
        font-size: 0.75rem;
        line-height: 1.5;
    }

    .decision-banner {
        margin: 1.2rem 0;
        padding: 25px;
        border: 1px solid rgba(244,239,230,0.16);
        background: #151519;
    }

    .decision-banner.approve {
        border-left: 5px solid #55b67a;
    }

    .decision-banner.review {
        border-left: 5px solid #d6a653;
    }

    .decision-banner.restrict {
        border-left: 5px solid #c51e25;
    }

    .decision-banner small {
        color: #aaa39a;
        font-family: monospace;
        letter-spacing: 0.14em;
    }

    .decision-banner strong {
        display: block;
        margin: 8px 0;
        font-family: Georgia, serif;
        font-size: 2.4rem;
    }

    .story-card {
        padding: 28px;
        border: 1px solid rgba(244,239,230,0.14);
        background:
            radial-gradient(
                circle at 90% 20%,
                rgba(197,30,37,0.18),
                transparent 35%
            ),
            #151519;
    }

    .story-card small {
        color: #c51e25;
        font-family: monospace;
        letter-spacing: 0.12em;
    }

    .story-card strong {
        display: block;
        margin: 20px 0 8px;
        font-family: Georgia, serif;
        font-size: 2.2rem;
    }

    .story-card p {
        color: #aaa39a;
        line-height: 1.7;
    }

    .version-chip {
        display: inline-block;
        margin: 4px 5px 4px 0;
        padding: 7px 10px;
        border: 1px solid rgba(244,239,230,0.17);
        color: #aaa39a;
        font-family: monospace;
        font-size: 0.68rem;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(244,239,230,0.12);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 7px;
    }

    .stTabs [data-baseweb="tab"] {
        border: 1px solid rgba(244,239,230,0.12);
        background: #151519;
    }

    @media (max-width: 900px) {
        .pipeline {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(
    path: Path,
) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_dashboard_data() -> dict:
    required_paths = [
        MODEL_METRICS_PATH,
        HEURISTIC_METRICS_PATH,
        HYBRID_METRICS_PATH,
        FEATURE_IMPORTANCE_PATH,
        HYBRID_RESULTS_PATH,
        TRAINING_DATA_PATH,
        DATA_MANIFEST_PATH,
        RETURN_REQUESTS_PATH,
    ]

    missing_paths = [str(path) for path in required_paths if not path.exists()]

    if missing_paths:
        raise FileNotFoundError(f"Required dashboard artifacts are missing: {missing_paths}")

    return {
        "model_metrics": read_json(MODEL_METRICS_PATH),
        "heuristic_metrics": read_json(HEURISTIC_METRICS_PATH),
        "hybrid_metrics": read_json(HYBRID_METRICS_PATH),
        "feature_importance": pd.read_csv(FEATURE_IMPORTANCE_PATH),
        "hybrid_results": pd.read_csv(
            HYBRID_RESULTS_PATH,
            parse_dates=["event_time"],
        ),
        "training_data": pd.read_csv(
            TRAINING_DATA_PATH,
            parse_dates=["event_time"],
        ),
        "manifest": read_json(DATA_MANIFEST_PATH),
        "return_requests": pd.read_csv(
            RETURN_REQUESTS_PATH,
            parse_dates=["event_time"],
        ),
    }


@st.cache_resource
def load_runtime():
    return load_scoring_runtime()


def style_figure(
    figure: go.Figure,
    height: int = 420,
) -> go.Figure:
    figure.update_layout(
        height=height,
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font={
            "color": PAPER,
            "family": "Arial",
        },
        title={
            "font": {
                "family": "Georgia",
                "size": 22,
            }
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        margin={
            "l": 45,
            "r": 25,
            "t": 80,
            "b": 45,
        },
    )

    figure.update_xaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
    )

    figure.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
    )

    return figure


def model_comparison_frame(
    data: dict,
) -> pd.DataFrame:
    model_metrics = data["model_metrics"]

    heuristic_metrics = data["heuristic_metrics"]["metrics"]

    hybrid_metrics = data["hybrid_metrics"]["metrics"]

    systems = {
        "Logistic": model_metrics["logistic_regression"],
        "XGBoost": model_metrics["xgboost"],
        "Heuristics": heuristic_metrics,
        "Hybrid": hybrid_metrics,
    }

    rows = []

    for system, metrics in systems.items():
        rows.append(
            {
                "system": system,
                "ROC-AUC": metrics["roc_auc"],
                "PR-AUC": metrics["pr_auc"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "Review rate": metrics["review_rate"],
                "False positives": metrics["false_positive"],
                "False negatives": metrics["false_negative"],
            }
        )

    return pd.DataFrame(rows)


def confusion_figure(
    metrics: dict,
    title: str,
) -> go.Figure:
    matrix = [
        [
            metrics["true_negative"],
            metrics["false_positive"],
        ],
        [
            metrics["false_negative"],
            metrics["true_positive"],
        ],
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[
                "Predicted legitimate",
                "Predicted fraud",
            ],
            y=[
                "Actual legitimate",
                "Actual fraud",
            ],
            colorscale=[
                [0, "#17171b"],
                [0.45, RED_DARK],
                [1, RED],
            ],
            text=matrix,
            texttemplate="%{text}",
            hovertemplate=("%{y}<br>%{x}<br>Records: %{z}<extra></extra>"),
            showscale=False,
        )
    )

    figure.update_layout(title=title)

    return style_figure(
        figure,
        height=380,
    )


def render_header() -> None:
    st.markdown(
        '<p class="hero-kicker">RETAIL RISK / ENGINEERING DEMONSTRATOR</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "# Refund risk,<br><span style='color:#c51e25'>under control.</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <p class="hero-copy">
        A working miniature of an end-to-end retail fraud platform:
        real transaction lineage, semi-synthetic fraud outcomes,
        XGBoost ranking, deterministic policy, hybrid routing,
        versioned artifacts and production-style API controls.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclosure">
        HONESTY BOUNDARY · The retail transactions and purchase-to-cancellation
        linkage originate from UCI Online Retail. Fraud labels, receipt state,
        identity mismatch, condition mismatch and selected operational signals
        are simulated. Metrics shown here are engineering-benchmark results,
        not Nordstrom production performance.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline() -> None:
    st.markdown(
        """
        <div class="pipeline">
            <div class="pipeline-node">
                <small>01 / SOURCE</small>
                <strong>Retail events</strong>
                <span>541,909 genuine UCI transaction lines.</span>
            </div>
            <div class="pipeline-node">
                <small>02 / LINK</small>
                <strong>Purchase attribution</strong>
                <span>Cancellation lines matched to prior purchases.</span>
            </div>
            <div class="pipeline-node">
                <small>03 / ENRICH</small>
                <strong>Risk context</strong>
                <span>Real history plus declared synthetic signals.</span>
            </div>
            <div class="pipeline-node">
                <small>04 / RANK</small>
                <strong>XGBoost</strong>
                <span>Learned fraud-ranking evidence.</span>
            </div>
            <div class="pipeline-node">
                <small>05 / CONTROL</small>
                <strong>Policy engine</strong>
                <span>Protective rules, hard blocks and explanations.</span>
            </div>
            <div class="pipeline-node">
                <small>06 / ROUTE</small>
                <strong>Hybrid action</strong>
                <span>Approve, manual review or restrict.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(
    data: dict,
) -> None:
    comparison = model_comparison_frame(data)

    hybrid_metrics = data["hybrid_metrics"]["metrics"]

    training_data = data["training_data"]

    return_requests = data["return_requests"]

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Source transaction lines",
        f"{SOURCE_LINE_ITEMS:,}",
    )

    second.metric(
        "Return requests",
        f"{len(return_requests):,}",
    )

    third.metric(
        "Modelling records",
        f"{len(training_data):,}",
    )

    fourth.metric(
        "Hybrid recall",
        f"{hybrid_metrics['recall']:.2%}",
    )

    render_pipeline()

    st.markdown(
        '<p class="section-kicker">01 / SYSTEM COMPARISON</p>',
        unsafe_allow_html=True,
    )

    st.subheader("Four systems, four responsibilities.")

    st.caption("All metrics use the same chronological test split. The target is semi-synthetic.")

    metric_columns = [
        "ROC-AUC",
        "PR-AUC",
        "Precision",
        "Recall",
        "Review rate",
    ]

    long_comparison = comparison.melt(
        id_vars="system",
        value_vars=metric_columns,
        var_name="metric",
        value_name="value",
    )

    comparison_figure = px.bar(
        long_comparison,
        x="system",
        y="value",
        color="metric",
        barmode="group",
        title=("Test-set quality and operational load"),
        color_discrete_sequence=[
            RED,
            BLUE,
            GREEN,
            AMBER,
            "#999999",
        ],
    )

    comparison_figure.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05],
    )

    st.plotly_chart(
        style_figure(
            comparison_figure,
            height=500,
        ),
        width="stretch",
    )

    display_comparison = comparison.copy()

    for column in metric_columns:
        display_comparison[column] = display_comparison[column].map(lambda value: f"{value:.2%}")

    st.dataframe(
        display_comparison,
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        '<p class="section-kicker">02 / OPERATING RESULT</p>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        xgboost = data["model_metrics"]["xgboost"]

        st.plotly_chart(
            confusion_figure(
                xgboost,
                "XGBoost threshold result",
            ),
            width="stretch",
        )

    with right:
        st.plotly_chart(
            confusion_figure(
                hybrid_metrics,
                "Hybrid review boundary",
            ),
            width="stretch",
        )


def render_model_comparison(
    data: dict,
) -> None:
    st.markdown(
        '<p class="section-kicker">MODEL LAB / RANKING SYSTEM</p>',
        unsafe_allow_html=True,
    )

    st.header("XGBoost as evidence, not authority.")

    st.write("The model ranks risk. It does not independently issue a hard restriction.")

    feature_importance = data["feature_importance"].copy()

    feature_importance["feature"] = (
        feature_importance["feature"]
        .str.replace(
            "numeric__",
            "",
            regex=False,
        )
        .str.replace(
            "categorical__",
            "",
            regex=False,
        )
        .str.replace(
            "return_channel_",
            "channel: ",
            regex=False,
        )
    )

    top_features = feature_importance.head(15).sort_values("importance")

    feature_figure = px.bar(
        top_features,
        x="importance",
        y="feature",
        orientation="h",
        title="Top XGBoost feature importance",
        color="importance",
        color_continuous_scale=[
            RED_DARK,
            RED,
            PAPER,
        ],
    )

    feature_figure.update_layout(coloraxis_showscale=False)

    st.plotly_chart(
        style_figure(
            feature_figure,
            height=560,
        ),
        width="stretch",
    )

    results = data["hybrid_results"].copy()

    results["label"] = np.where(
        results["is_synthetic_fraud"].eq(1),
        "Synthetic fraud",
        "Legitimate",
    )

    distribution_figure = px.histogram(
        results,
        x="model_output",
        color="label",
        nbins=45,
        barmode="overlay",
        opacity=0.72,
        title=("Raw XGBoost output by test label"),
        color_discrete_map={
            "Synthetic fraud": RED,
            "Legitimate": "#777777",
        },
    )

    distribution_figure.update_xaxes(
        title=("Model output (ranking score, not calibrated probability)")
    )

    st.plotly_chart(
        style_figure(
            distribution_figure,
            height=470,
        ),
        width="stretch",
    )

    first, second, third = st.columns(3)

    xgboost_metrics = data["model_metrics"]["xgboost"]

    first.metric(
        "XGBoost PR-AUC",
        f"{xgboost_metrics['pr_auc']:.4f}",
    )

    second.metric(
        "Recall",
        f"{xgboost_metrics['recall']:.2%}",
    )

    third.metric(
        "False negatives",
        xgboost_metrics["false_negative"],
    )


def render_decision_control(
    data: dict,
) -> None:
    st.markdown(
        '<p class="section-kicker">DECISION CONTROL / HYBRID ROUTING</p>',
        unsafe_allow_html=True,
    )

    st.header("Model evidence meets policy evidence.")

    results = data["hybrid_results"].copy()

    decision_order = [
        "APPROVE",
        "MANUAL_REVIEW",
        "RESTRICT",
    ]

    distribution = (
        results["hybrid_decision"]
        .value_counts()
        .reindex(
            decision_order,
            fill_value=0,
        )
        .rename_axis("decision")
        .reset_index(name="records")
    )

    quality = (
        results.groupby("hybrid_decision")["is_synthetic_fraud"]
        .agg(
            records="count",
            fraud_records="sum",
            fraud_rate="mean",
        )
        .reindex(decision_order)
        .reset_index()
    )

    left, right = st.columns(2)

    with left:
        decision_figure = px.bar(
            distribution,
            x="decision",
            y="records",
            title="Operational decision volume",
            color="decision",
            color_discrete_map={
                "APPROVE": GREEN,
                "MANUAL_REVIEW": AMBER,
                "RESTRICT": RED,
            },
        )

        st.plotly_chart(
            style_figure(decision_figure),
            width="stretch",
        )

    with right:
        quality_figure = px.bar(
            quality,
            x="hybrid_decision",
            y="fraud_rate",
            title=("Synthetic fraud concentration by route"),
            color="hybrid_decision",
            color_discrete_map={
                "APPROVE": GREEN,
                "MANUAL_REVIEW": AMBER,
                "RESTRICT": RED,
            },
        )

        quality_figure.update_yaxes(
            tickformat=".0%",
            range=[0, 1],
        )

        st.plotly_chart(
            style_figure(quality_figure),
            width="stretch",
        )

    st.dataframe(
        quality,
        hide_index=True,
        width="stretch",
        column_config={
            "hybrid_decision": ("Decision"),
            "records": ("Records"),
            "fraud_records": ("Synthetic fraud records"),
            "fraud_rate": st.column_config.NumberColumn(
                "Synthetic fraud rate",
                format="percent",
            ),
        },
    )

    st.markdown(
        '<p class="section-kicker">RULE INTELLIGENCE</p>',
        unsafe_allow_html=True,
    )

    rules = results["triggered_rules"].fillna("").str.split("|").explode()

    rules = rules.loc[rules.ne("")]

    rule_counts = (
        rules.value_counts()
        .rename_axis("rule")
        .reset_index(name="triggers")
        .sort_values("triggers")
    )

    rule_figure = px.bar(
        rule_counts,
        x="triggers",
        y="rule",
        orientation="h",
        title="Deterministic policy triggers",
        color="triggers",
        color_continuous_scale=[
            RED_DARK,
            RED,
            PAPER,
        ],
    )

    rule_figure.update_layout(coloraxis_showscale=False)

    st.plotly_chart(
        style_figure(
            rule_figure,
            height=500,
        ),
        width="stretch",
    )

    largest = results.sort_values(
        "gross_value",
        ascending=False,
    ).iloc[0]

    st.markdown(
        f"""
        <div class="story-card">
            <small>FALSE-POSITIVE PREVENTION / EXACT REVERSAL</small>
            <strong>£{largest["gross_value"]:,.2f} approved safely.</strong>
            <p>
            Invoice {largest["InvoiceNo"]} reversed an earlier purchase
            exactly. XGBoost output remained {largest["model_output"]:.6f};
            the deterministic protection contributed
            {largest["heuristic_raw_score"]:.0f} points, producing a hybrid
            score of {largest["hybrid_score"]:.0f}.
            The system approved the event rather than treating amount alone
            as evidence of fraud.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_provenance(
    data: dict,
) -> None:
    st.markdown(
        '<p class="section-kicker">DATA CONTRACT / PROVENANCE</p>',
        unsafe_allow_html=True,
    )

    st.header("Real behaviour. Declared simulation.")

    manifest = data["manifest"]

    real_features = manifest["real_derived_features"]

    synthetic_features = manifest["synthetic_features"]

    first, second, third, fourth = st.columns(4)

    first.metric(
        "UCI source rows",
        f"{SOURCE_LINE_ITEMS:,}",
    )

    second.metric(
        "Invoice events",
        f"{SOURCE_INVOICE_EVENTS:,}",
    )

    third.metric(
        "Real derived features",
        len(real_features),
    )

    fourth.metric(
        "Synthetic features",
        len(synthetic_features),
    )

    provenance = pd.DataFrame(
        {
            "feature_type": [
                "Real-derived",
                "Synthetic",
            ],
            "count": [
                len(real_features),
                len(synthetic_features),
            ],
        }
    )

    left, right = st.columns([0.8, 1.2])

    with left:
        provenance_figure = px.pie(
            provenance,
            names="feature_type",
            values="count",
            hole=0.58,
            title=("Model-feature provenance"),
            color="feature_type",
            color_discrete_map={
                "Real-derived": BLUE,
                "Synthetic": RED,
            },
        )

        st.plotly_chart(
            style_figure(provenance_figure),
            width="stretch",
        )

    with right:
        real_tab, synthetic_tab = st.tabs(
            [
                "Real-derived features",
                "Synthetic features",
            ]
        )

        with real_tab:
            st.dataframe(
                pd.DataFrame(
                    {
                        "feature": (real_features),
                        "source": ("UCI transaction history"),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

        with synthetic_tab:
            st.dataframe(
                pd.DataFrame(
                    {
                        "feature": (synthetic_features),
                        "source": ("Declared simulation"),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

    training_data = data["training_data"]

    synthetic_fraud = training_data.loc[training_data["is_synthetic_fraud"].eq(1)]

    scenario_counts = (
        synthetic_fraud["synthetic_scenario"]
        .value_counts()
        .rename_axis("scenario")
        .reset_index(name="records")
    )

    scenario_figure = px.bar(
        scenario_counts.sort_values("records"),
        x="records",
        y="scenario",
        orientation="h",
        title=("Semi-synthetic fraud scenarios"),
        color="records",
        color_continuous_scale=[
            RED_DARK,
            RED,
            PAPER,
        ],
    )

    scenario_figure.update_layout(coloraxis_showscale=False)

    st.plotly_chart(
        style_figure(scenario_figure),
        width="stretch",
    )

    return_requests = data["return_requests"]

    linkage = (
        return_requests["linkage_status"]
        .value_counts()
        .rename_axis("linkage_status")
        .reset_index(name="events")
    )

    linkage_figure = px.bar(
        linkage.sort_values("events"),
        x="events",
        y="linkage_status",
        orientation="h",
        title=("Purchase-to-cancellation linkage outcomes"),
        color="events",
        color_continuous_scale=[
            "#303039",
            BLUE,
        ],
    )

    linkage_figure.update_layout(coloraxis_showscale=False)

    st.plotly_chart(
        style_figure(linkage_figure),
        width="stretch",
    )

    st.markdown(
        f"""
        <div class="disclosure">
        SOURCE · UCI Online Retail dataset 352 · DOI {manifest["source_doi"]}
        · License {manifest["source_license"]}. Target provenance:
        {manifest["target_provenance"]}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_live_scorer() -> None:
    st.markdown(
        '<p class="section-kicker">LIVE DECISION / INTERACTIVE TRACE</p>',
        unsafe_allow_html=True,
    )

    st.header("Move the evidence. Watch the decision.")

    st.write("This form calls the same serialized XGBoost model and YAML policy used by the API.")

    with st.form("live-refund-scorer"):
        basic, history, linkage, controls = st.tabs(
            [
                "Return",
                "Customer history",
                "Purchase linkage",
                "Operational signals",
            ]
        )

        with basic:
            left, right = st.columns(2)

            with left:
                gross_value = st.number_input(
                    "Refund value (£)",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=185.0,
                    step=10.0,
                )

                line_count = st.number_input(
                    "Line items",
                    min_value=1,
                    max_value=10_000,
                    value=1,
                )

            with right:
                unique_skus = st.number_input(
                    "Unique SKUs",
                    min_value=1,
                    max_value=10_000,
                    value=1,
                )

                total_units = st.number_input(
                    "Total units",
                    min_value=1.0,
                    max_value=1_000_000.0,
                    value=1.0,
                )

        with history:
            left, right = st.columns(2)

            with left:
                previous_purchase_count = st.number_input(
                    "Previous purchases",
                    min_value=0,
                    value=4,
                )

                previous_cancellation_count = st.number_input(
                    "Previous cancellations",
                    min_value=0,
                    value=0,
                )

                historical_cancellation_rate = st.slider(
                    "Historical cancellation rate",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                )

            with right:
                historical_cancel_value_ratio = st.number_input(
                    "Historical cancelled-value ratio",
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                )

                customer_tenure_days = st.number_input(
                    "Observed customer tenure (days)",
                    min_value=0.0,
                    value=180.0,
                )

                hours_since_previous_event = st.number_input(
                    "Hours since previous event",
                    min_value=-1.0,
                    value=72.0,
                )

        with linkage:
            matched_line_ratio = st.slider(
                "Matched line ratio",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
            )

            matched_quantity_ratio = st.slider(
                "Matched quantity ratio",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
            )

            matched_value_ratio = st.slider(
                "Matched value ratio",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
            )

            exact_reversal_ratio = st.slider(
                "Exact reversal ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
            )

            median_days_since_purchase = st.number_input(
                "Median days since purchase",
                min_value=-1.0,
                value=14.0,
            )

        with controls:
            left, right = st.columns(2)

            with left:
                receipt_present = int(
                    st.toggle(
                        "Original receipt present",
                        value=True,
                    )
                )

                identity_mismatch = int(
                    st.toggle(
                        "Identity mismatch",
                        value=False,
                    )
                )

                condition_mismatch = int(
                    st.toggle(
                        "Item-condition mismatch",
                        value=False,
                    )
                )

            with right:
                delivery_scan_consistent = int(
                    st.toggle(
                        "Delivery scan consistent",
                        value=True,
                    )
                )

                linked_accounts_30d = st.number_input(
                    "Accounts linked in 30 days",
                    min_value=1,
                    value=1,
                )

                returns_30d = st.number_input(
                    "Returns in 30 days",
                    min_value=0,
                    value=0,
                )

                return_channel = st.selectbox(
                    "Return channel",
                    [
                        "STORE",
                        "MAIL",
                        "DROP_OFF",
                    ],
                )

        submitted = st.form_submit_button(
            "RUN HYBRID DECISION",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    payload = RefundScoreRequest(
        event_id="DASHBOARD-LIVE-EVENT",
        gross_value=gross_value,
        line_count=line_count,
        unique_skus=unique_skus,
        total_units=total_units,
        previous_purchase_count=(previous_purchase_count),
        previous_cancellation_count=(previous_cancellation_count),
        historical_cancellation_rate=(historical_cancellation_rate),
        historical_cancel_value_ratio=(historical_cancel_value_ratio),
        matched_line_ratio=(matched_line_ratio),
        matched_quantity_ratio=(matched_quantity_ratio),
        matched_value_ratio=(matched_value_ratio),
        exact_reversal_ratio=(exact_reversal_ratio),
        median_days_since_purchase=(median_days_since_purchase),
        customer_tenure_days=(customer_tenure_days),
        hours_since_previous_event=(hours_since_previous_event),
        receipt_present=receipt_present,
        identity_mismatch=identity_mismatch,
        condition_mismatch=(condition_mismatch),
        linked_accounts_30d=(linked_accounts_30d),
        returns_30d=returns_30d,
        delivery_scan_consistent=(delivery_scan_consistent),
        return_channel=return_channel,
    )

    runtime = load_runtime()

    decision = runtime.engine.decide(
        record=payload.to_engine_record(),
        manual_review_threshold=(runtime.manual_review_threshold),
    )

    action_class = {
        "APPROVE": "approve",
        "MANUAL_REVIEW": "review",
        "RESTRICT": "restrict",
    }[decision.action]

    st.markdown(
        f"""
        <div class="decision-banner {action_class}">
            <small>HYBRID DECISION</small>
            <strong>{decision.action}</strong>
            <span>{decision.reason}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Raw model output",
        f"{decision.score.model_output:.4f}",
    )

    second.metric(
        "Model evidence",
        f"{decision.score.model_evidence:.2f}",
    )

    third.metric(
        "Policy evidence",
        f"{decision.score.heuristic_raw_score:.2f}",
    )

    fourth.metric(
        "Hybrid score",
        f"{decision.score.hybrid_score:.2f}",
    )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=decision.score.hybrid_score,
            number={
                "suffix": " / 100",
                "font": {
                    "color": PAPER,
                },
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": PAPER,
                },
                "bar": {
                    "color": RED,
                },
                "bgcolor": PANEL,
                "bordercolor": GRID,
                "steps": [
                    {
                        "range": [
                            0,
                            runtime.manual_review_threshold,
                        ],
                        "color": ("rgba(85,182,122,0.22)"),
                    },
                    {
                        "range": [
                            runtime.manual_review_threshold,
                            runtime.engine.restrict_threshold,
                        ],
                        "color": ("rgba(214,166,83,0.25)"),
                    },
                    {
                        "range": [
                            runtime.engine.restrict_threshold,
                            100,
                        ],
                        "color": ("rgba(197,30,37,0.28)"),
                    },
                ],
                "threshold": {
                    "line": {
                        "color": PAPER,
                        "width": 3,
                    },
                    "value": (runtime.manual_review_threshold),
                },
            },
            title={"text": ("Hybrid decision evidence")},
        )
    )

    st.plotly_chart(
        style_figure(
            gauge,
            height=390,
        ),
        width="stretch",
    )

    st.subheader("Triggered policy rules")

    if decision.score.triggered_rules:
        for rule in decision.score.triggered_rules:
            st.code(
                rule,
                language=None,
            )
    else:
        st.success("No deterministic rules fired.")

    st.caption(
        f"Model {runtime.model_version} · "
        f"Policy {runtime.policy_name} "
        f"{runtime.policy_version} · "
        f"Controller "
        f"{runtime.decision_policy_version}"
    )


def render_architecture(
    data: dict,
) -> None:
    st.markdown(
        '<p class="section-kicker">SYSTEM ARCHITECTURE / MLOPS</p>',
        unsafe_allow_html=True,
    )

    st.header("A decision system, not merely a model.")

    render_pipeline()

    st.subheader("AWS and Airflow → Vertex AI target mapping")

    migration = pd.DataFrame(
        [
            {
                "Legacy responsibility": ("Airflow training DAG"),
                "Vertex AI target": ("Vertex AI Pipeline"),
                "Control gained": ("Typed, repeatable pipeline components"),
            },
            {
                "Legacy responsibility": ("Environment-specific training job"),
                "Vertex AI target": ("Custom Training"),
                "Control gained": ("Isolated and reproducible execution"),
            },
            {
                "Legacy responsibility": ("Scattered model artifacts"),
                "Vertex AI target": ("Model Registry"),
                "Control gained": ("Version, lineage and promotion state"),
            },
            {
                "Legacy responsibility": ("Manual parameter experiments"),
                "Vertex AI target": ("Vertex AI Vizier"),
                "Control gained": ("Managed hyperparameter search"),
            },
            {
                "Legacy responsibility": ("Custom release scripts"),
                "Vertex AI target": ("Workflows + endpoint deployment"),
                "Control gained": ("Canary routing and reversible release"),
            },
            {
                "Legacy responsibility": ("Fragmented runtime alerts"),
                "Vertex AI target": ("Cloud Monitoring"),
                "Control gained": ("Data, model and service telemetry"),
            },
        ]
    )

    st.dataframe(
        migration,
        hide_index=True,
        width="stretch",
    )

    st.subheader("Frozen system versions")

    runtime = load_runtime()

    st.markdown(
        f"""
        <span class="version-chip">
            {runtime.model_version}
        </span>
        <span class="version-chip">
            {runtime.policy_name}:{runtime.policy_version}
        </span>
        <span class="version-chip">
            {runtime.decision_policy_version}
        </span>
        <span class="version-chip">
            API:v1
        </span>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Downloadable evidence")

    first, second = st.columns(2)

    with first:
        st.download_button(
            "Download hybrid test results",
            data=(data["hybrid_results"].to_csv(index=False)),
            file_name=("hybrid_test_results.csv"),
            mime="text/csv",
            width="stretch",
        )

    with second:
        st.download_button(
            "Download hybrid metrics",
            data=json.dumps(
                data["hybrid_metrics"],
                indent=2,
            ),
            file_name="hybrid_metrics.json",
            mime="application/json",
            width="stretch",
        )


def render_sidebar(
    runtime,
) -> str:
    st.sidebar.markdown("## ⚔ REFUND RISK")

    st.sidebar.caption("LOCAL CONTROL ROOM")

    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Model comparison",
            "Decision control",
            "Data provenance",
            "Live scorer",
            "Architecture",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()

    st.sidebar.success("SCORING RUNTIME READY")

    st.sidebar.caption(runtime.model_version)

    st.sidebar.caption(f"{runtime.policy_name} {runtime.policy_version}")

    st.sidebar.divider()

    st.sidebar.caption(
        "Fraud outcomes are semi-synthetic. No Nordstrom customer or production data is included."
    )

    return page


def main() -> None:
    try:
        data = load_dashboard_data()
        runtime = load_runtime()

    except (
        FileNotFoundError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
    ) as error:
        st.error("Dashboard artifacts could not be loaded.")

        st.exception(error)
        st.stop()

    page = render_sidebar(runtime)

    render_header()

    if page == "Overview":
        render_overview(data)

    elif page == "Model comparison":
        render_model_comparison(data)

    elif page == "Decision control":
        render_decision_control(data)

    elif page == "Data provenance":
        render_data_provenance(data)

    elif page == "Live scorer":
        render_live_scorer()

    elif page == "Architecture":
        render_architecture(data)


if __name__ == "__main__":
    main()
