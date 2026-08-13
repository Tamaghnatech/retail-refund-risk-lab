from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
OUTPUT = PROJECT_ROOT / "docs" / "assets" / "charts"

BACKGROUND = "#0b0b0e"
PANEL = "#151519"
PAPER = "#f4efe6"
MUTED = "#aaa39a"
GRID = "#34343a"
RED = "#c91f28"
DARK_RED = "#711117"
GREEN = "#57b87d"
AMBER = "#d9a84f"
BLUE = "#72a0ef"

DECISION_COLORS = {
    "APPROVE": GREEN,
    "MANUAL_REVIEW": AMBER,
    "RESTRICT": RED,
}

MODEL_COLORS = {
    "Logistic regression": "#8b8b93",
    "XGBoost": RED,
    "Heuristics": AMBER,
    "Hybrid controller": PAPER,
}

plt.rcParams.update(
    {
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": PAPER,
        "axes.titlecolor": PAPER,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": PAPER,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlesize": 17,
        "axes.labelsize": 11,
        "grid.color": GRID,
        "grid.alpha": 0.75,
        "grid.linewidth": 0.8,
    }
)


def read_json(path: Path) -> dict:
    """Read one JSON artifact."""

    if not path.exists():
        raise FileNotFoundError(f"Required artifact does not exist: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    """Save a tightly cropped SVG asset."""

    destination = OUTPUT / filename

    figure.savefig(
        destination,
        format="svg",
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )

    plt.close(figure)

    print(f"Saved: {destination}")


def add_disclosure(
    figure: plt.Figure,
    text: str,
) -> None:
    """Add a consistent evidence disclosure to a chart."""

    figure.text(
        0.01,
        0.015,
        text,
        color=MUTED,
        fontsize=8.5,
        family="monospace",
    )


def clean_feature_name(feature: str) -> str:
    """Make transformed feature names readable."""

    cleaned = feature

    for prefix in (
        "numeric__",
        "categorical__",
    ):
        cleaned = cleaned.removeprefix(prefix)

    cleaned = cleaned.replace("return_channel_", "channel: ")

    return cleaned.replace("_", " ")


def create_hero_asset() -> None:
    """Create a cinematic SVG header for the README."""

    destination = OUTPUT / "hero.svg"

    svg = """
<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="540"
     viewBox="0 0 1600 540" role="img"
     aria-labelledby="title description">
  <title id="title">Refund Risk Decision System</title>
  <desc id="description">
    Portfolio-safe retail refund risk engineering demonstrator.
  </desc>

  <defs>
    <linearGradient id="background" x1="0" x2="1">
      <stop offset="0%" stop-color="#09090c"/>
      <stop offset="70%" stop-color="#10090b"/>
      <stop offset="100%" stop-color="#2b090d"/>
    </linearGradient>

    <linearGradient id="blade" x1="0" x2="1">
      <stop offset="0%" stop-color="#8d8d93"/>
      <stop offset="45%" stop-color="#f4efe6"/>
      <stop offset="75%" stop-color="#b8b8bd"/>
      <stop offset="100%" stop-color="#ffffff"/>
    </linearGradient>

    <filter id="glow">
      <feGaussianBlur stdDeviation="7" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <rect width="1600" height="540" fill="url(#background)"/>

  <circle cx="1335" cy="135" r="330" fill="#c91f28" opacity="0.82"/>
  <circle cx="1335" cy="135" r="255" fill="none"
          stroke="#f4efe6" stroke-opacity="0.16"/>

  <text x="82" y="92" fill="#c91f28"
        font-family="monospace" font-size="19"
        letter-spacing="7">
    RETAIL RISK / ENGINEERING DEMONSTRATOR
  </text>

  <text x="78" y="225" fill="#f4efe6"
        font-family="Georgia, serif" font-size="98"
        font-weight="700">
    Refund risk,
  </text>

  <text x="78" y="328" fill="#c91f28"
        font-family="Georgia, serif" font-size="98"
        font-weight="700">
    under control.
  </text>

  <text x="84" y="398" fill="#aaa39a"
        font-family="Arial, sans-serif" font-size="23">
    XGBoost ranking · deterministic policy · hybrid routing · auditable API
  </text>

  <text x="84" y="454" fill="#77777e"
        font-family="monospace" font-size="16"
        letter-spacing="2">
    REAL TRANSACTION LINEAGE / DECLARED SEMI-SYNTHETIC OUTCOMES
  </text>

  <g transform="translate(1070 355) rotate(-31)">
    <rect x="-180" y="-17" width="205" height="34" rx="7"
          fill="#16161a" stroke="#b08e60" stroke-width="7"/>
    <path d="M-165 -15 L-135 15 L-105 -15 L-75 15 L-45 -15 L-15 15"
          fill="none" stroke="#b08e60" stroke-width="10"/>
    <rect x="15" y="-49" width="25" height="98"
          fill="#8d1118" stroke="#c91f28" stroke-width="7"/>
    <path d="M40 -17 L365 -17 Q435 -12 488 0
             Q435 12 365 17 L40 17 Z"
          fill="url(#blade)" stroke="#f4efe6" stroke-width="4"
          filter="url(#glow)"/>
    <path d="M75 0 L415 0"
          stroke="#73737a" stroke-width="5" opacity="0.65"/>
  </g>

  <text x="1450" y="465" fill="#f4efe6"
        opacity="0.62" font-size="92"
        font-family="serif">
    制御
  </text>
</svg>
""".strip()

    destination.write_text(svg, encoding="utf-8")

    print(f"Saved: {destination}")


def create_benchmark_comparison(
    model_metrics: dict,
    heuristic_metrics: dict,
    hybrid_metrics: dict,
) -> None:
    """Compare ranking and routing quality across system components."""

    systems = {
        "Logistic regression": model_metrics["logistic_regression"],
        "XGBoost": model_metrics["xgboost"],
        "Heuristics": heuristic_metrics["metrics"],
        "Hybrid controller": hybrid_metrics["metrics"],
    }

    metric_mapping = {
        "PR-AUC": "pr_auc",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "Balanced accuracy": "balanced_accuracy",
    }

    figure, axis = plt.subplots(figsize=(15, 7.5))

    x_positions = np.arange(len(metric_mapping))
    width = 0.19

    for index, (system_name, metrics) in enumerate(systems.items()):
        offset = (index - 1.5) * width

        values = [metrics[artifact_name] for artifact_name in metric_mapping.values()]

        bars = axis.bar(
            x_positions + offset,
            values,
            width,
            label=system_name,
            color=MODEL_COLORS[system_name],
            edgecolor=BACKGROUND,
            linewidth=0.7,
        )

        axis.bar_label(
            bars,
            labels=[f"{value:.2f}" for value in values],
            color=PAPER,
            fontsize=8,
            padding=3,
            rotation=90,
        )

    axis.set_title(
        "Benchmark comparison",
        loc="left",
        pad=24,
    )
    axis.text(
        0,
        1.015,
        "Temporal test split · higher is better",
        transform=axis.transAxes,
        color=MUTED,
        fontsize=10,
    )

    axis.set_xticks(
        x_positions,
        list(metric_mapping),
    )
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.grid(axis="y")
    axis.set_axisbelow(True)

    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        labelcolor=PAPER,
    )

    figure.subplots_adjust(
        bottom=0.22,
        top=0.86,
    )

    add_disclosure(
        figure,
        (
            "Fraud outcomes are semi-synthetic. These are reproducible "
            "engineering-benchmark results, not production performance."
        ),
    )

    save_figure(
        figure,
        "benchmark-comparison.svg",
    )


def create_feature_importance() -> None:
    """Plot the most influential XGBoost features."""

    path = ARTIFACTS / "feature_importance.csv"

    frame = pd.read_csv(path)

    top_features = frame.nlargest(12, "importance").sort_values("importance").copy()

    top_features["display_feature"] = top_features["feature"].map(clean_feature_name)

    color_scale = np.linspace(0.38, 1.0, len(top_features))

    colors = [
        (RED if value >= 0.75 else DARK_RED if value < 0.52 else "#a51a22") for value in color_scale
    ]

    colors[-1] = PAPER

    figure, axis = plt.subplots(figsize=(14, 8))

    bars = axis.barh(
        top_features["display_feature"],
        top_features["importance"],
        color=colors,
        height=0.7,
    )

    axis.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in top_features["importance"]],
        color=PAPER,
        fontsize=9,
        padding=5,
    )

    axis.set_title(
        "XGBoost feature importance",
        loc="left",
        pad=24,
    )

    axis.text(
        0,
        1.015,
        "Top transformed features by fitted model importance",
        transform=axis.transAxes,
        color=MUTED,
        fontsize=10,
    )

    axis.set_xlabel("Importance")
    axis.set_ylabel("")
    axis.grid(axis="x")
    axis.set_axisbelow(True)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    figure.subplots_adjust(
        left=0.28,
        bottom=0.10,
        top=0.86,
    )

    add_disclosure(
        figure,
        (
            "Feature importance describes this fitted benchmark model. "
            "It does not establish causality."
        ),
    )

    save_figure(
        figure,
        "feature-importance.svg",
    )


def create_decision_routing() -> None:
    """Visualize operational volume and fraud concentration by route."""

    path = ARTIFACTS / "hybrid_test_results.csv"

    frame = pd.read_csv(path)

    order = [
        "APPROVE",
        "MANUAL_REVIEW",
        "RESTRICT",
    ]

    summary = (
        frame.groupby("hybrid_decision")["is_synthetic_fraud"]
        .agg(
            records="size",
            synthetic_fraud_records="sum",
            synthetic_fraud_rate="mean",
        )
        .reindex(order)
        .fillna(0)
    )

    colors = [DECISION_COLORS[decision] for decision in order]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6.8),
    )

    volume_bars = axes[0].bar(
        order,
        summary["records"],
        color=colors,
        width=0.65,
    )

    axes[0].bar_label(
        volume_bars,
        labels=[f"{int(value):,}" for value in summary["records"]],
        color=PAPER,
        fontsize=11,
        padding=5,
    )

    axes[0].set_title(
        "Operational decision volume",
        loc="left",
        pad=22,
    )
    axes[0].set_ylabel("Test records")
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)

    rate_values = summary["synthetic_fraud_rate"] * 100

    rate_bars = axes[1].bar(
        order,
        rate_values,
        color=colors,
        width=0.65,
    )

    axes[1].bar_label(
        rate_bars,
        labels=[f"{value:.1f}%" for value in rate_values],
        color=PAPER,
        fontsize=11,
        padding=5,
    )

    axes[1].set_title(
        "Synthetic-fraud concentration",
        loc="left",
        pad=22,
    )
    axes[1].set_ylabel("Synthetic fraud rate")
    axes[1].set_ylim(
        0,
        max(100, float(rate_values.max()) + 12),
    )
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)

    for axis in axes:
        axis.tick_params(
            axis="x",
            labelsize=9,
        )

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.suptitle(
        "Hybrid controller routing",
        x=0.05,
        y=0.99,
        horizontalalignment="left",
        fontsize=21,
        fontweight="bold",
    )

    figure.subplots_adjust(
        left=0.07,
        right=0.98,
        bottom=0.13,
        top=0.80,
        wspace=0.20,
    )

    add_disclosure(
        figure,
        (
            "The target is semi-synthetic. Routing volume demonstrates "
            "controller behaviour on the chronological test split."
        ),
    )

    save_figure(
        figure,
        "decision-routing.svg",
    )


def create_confusion_matrices(
    model_metrics: dict,
    heuristic_metrics: dict,
    hybrid_metrics: dict,
) -> None:
    """Render confusion matrices for every evaluated component."""

    systems = {
        "Logistic regression": model_metrics["logistic_regression"],
        "XGBoost": model_metrics["xgboost"],
        "Heuristics": heuristic_metrics["metrics"],
        "Hybrid controller": hybrid_metrics["metrics"],
    }

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(17, 5.2),
    )

    color_map = LinearSegmentedColormap.from_list(
        "refund_risk_red",
        [PANEL, DARK_RED, RED, PAPER],
    )

    for axis, (name, metrics) in zip(
        axes,
        systems.items(),
        strict=True,
    ):
        matrix = np.array(
            [
                [
                    metrics["true_positive"],
                    metrics["false_negative"],
                ],
                [
                    metrics["false_positive"],
                    metrics["true_negative"],
                ],
            ]
        )

        axis.imshow(
            matrix,
            cmap=color_map,
            aspect="equal",
        )

        annotations = [
            ["TP", "FN"],
            ["FP", "TN"],
        ]

        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    (f"{annotations[row][column]}\n{matrix[row, column]:,}"),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color=PAPER,
                )

        axis.set_title(
            name,
            fontsize=13,
            pad=15,
        )

        axis.set_xticks(
            [0, 1],
            ["Flagged", "Approved"],
        )

        axis.set_yticks(
            [0, 1],
            ["Fraud", "Legitimate"],
        )

        axis.tick_params(
            axis="both",
            length=0,
            labelsize=9,
        )

    figure.suptitle(
        "Error profile by system",
        x=0.03,
        y=1.02,
        horizontalalignment="left",
        fontsize=21,
        fontweight="bold",
    )

    figure.subplots_adjust(
        left=0.05,
        right=0.99,
        bottom=0.17,
        top=0.80,
        wspace=0.32,
    )

    add_disclosure(
        figure,
        (
            "Positive class = simulated fraud outcome. Thresholds were "
            "selected using the validation split before test evaluation."
        ),
    )

    save_figure(
        figure,
        "confusion-matrices.svg",
    )


def create_policy_rule_chart(
    heuristic_metrics: dict,
) -> None:
    """Plot deterministic-policy rule activity."""

    rule_counts = pd.Series(
        heuristic_metrics["rule_trigger_counts"],
        name="trigger_count",
    ).sort_values()

    labels = [rule.replace("_", " ").title() for rule in rule_counts.index]

    colors = [
        (PAPER if rule == "EXACT_REVERSAL_PROTECTION" else RED if "MISMATCH" in rule else AMBER)
        for rule in rule_counts.index
    ]

    figure, axis = plt.subplots(figsize=(14, 7.6))

    bars = axis.barh(
        labels,
        rule_counts.values,
        color=colors,
        height=0.68,
    )

    axis.bar_label(
        bars,
        labels=[f"{int(value):,}" for value in rule_counts.values],
        color=PAPER,
        fontsize=10,
        padding=5,
    )

    axis.set_title(
        "Deterministic policy activity",
        loc="left",
        pad=24,
    )

    axis.text(
        0,
        1.015,
        ("Protective, review and restriction signals on the temporal test split"),
        transform=axis.transAxes,
        color=MUTED,
        fontsize=10,
    )

    axis.set_xlabel("Rule triggers")
    axis.set_ylabel("")
    axis.grid(axis="x")
    axis.set_axisbelow(True)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    figure.subplots_adjust(
        left=0.31,
        bottom=0.10,
        top=0.85,
    )

    add_disclosure(
        figure,
        ("Rules are explainable policy evidence. One request may trigger more than one rule."),
    )

    save_figure(
        figure,
        "policy-rule-activity.svg",
    )


def create_provenance_chart() -> None:
    """Visualize real-derived versus simulated model features."""

    manifest_path = PROCESSED_DATA / "refund_fraud_manifest.json"

    manifest = read_json(manifest_path)

    real_count = len(manifest["real_derived_features"])
    synthetic_count = len(manifest["synthetic_features"])

    values = [
        real_count,
        synthetic_count,
    ]

    labels = [
        f"Real-derived features\n{real_count}",
        f"Synthetic operational features\n{synthetic_count}",
    ]

    figure, axis = plt.subplots(figsize=(9, 7.4))

    wedges, _ = axis.pie(
        values,
        startangle=90,
        colors=[BLUE, RED],
        wedgeprops={
            "width": 0.36,
            "edgecolor": BACKGROUND,
            "linewidth": 3,
        },
    )

    axis.text(
        0,
        0.06,
        f"{sum(values)}",
        ha="center",
        va="center",
        fontsize=38,
        fontweight="bold",
        color=PAPER,
    )

    axis.text(
        0,
        -0.15,
        "MODEL FEATURES",
        ha="center",
        va="center",
        fontsize=10,
        family="monospace",
        color=MUTED,
    )

    axis.set_title(
        "Feature provenance contract",
        pad=28,
    )

    axis.legend(
        wedges,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=False,
        labelcolor=PAPER,
    )

    figure.subplots_adjust(
        bottom=0.18,
        top=0.84,
    )

    add_disclosure(
        figure,
        (
            "Real-derived features originate from UCI transaction "
            "history. Fraud outcomes and listed operational context "
            "are simulated."
        ),
    )

    save_figure(
        figure,
        "feature-provenance.svg",
    )


def main() -> None:
    """Export every permanent README visualization."""

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_metrics = read_json(ARTIFACTS / "model_metrics.json")

    heuristic_metrics = read_json(ARTIFACTS / "heuristic_metrics.json")

    hybrid_metrics = read_json(ARTIFACTS / "hybrid_metrics.json")

    create_hero_asset()

    create_benchmark_comparison(
        model_metrics=model_metrics,
        heuristic_metrics=heuristic_metrics,
        hybrid_metrics=hybrid_metrics,
    )

    create_feature_importance()

    create_decision_routing()

    create_confusion_matrices(
        model_metrics=model_metrics,
        heuristic_metrics=heuristic_metrics,
        hybrid_metrics=hybrid_metrics,
    )

    create_policy_rule_chart(
        heuristic_metrics=heuristic_metrics,
    )

    create_provenance_chart()

    print("\nREADME visualization export completed.")


if __name__ == "__main__":
    main()
