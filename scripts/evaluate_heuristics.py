from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(SOURCE_DIRECTORY),
    )


from refund_fraud.heuristics import HeuristicEngine
from refund_fraud.model import (
    TARGET_COLUMN,
    chronological_split,
    evaluate_probabilities,
)

TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "refund_fraud_training.csv"

POLICY_PATH = PROJECT_ROOT / "config" / "heuristics.yaml"

RESULTS_PATH = PROJECT_ROOT / "artifacts" / "heuristic_test_results.csv"

METRICS_PATH = PROJECT_ROOT / "artifacts" / "heuristic_metrics.json"


def print_metrics(
    metrics: dict[str, float | int],
) -> None:
    """Print heuristic evaluation metrics consistently."""

    print("\nHEURISTIC TEST METRICS")
    print("=" * 65)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric:<30} {value:.4f}")
        else:
            print(f"{metric:<30} {value}")


def print_decision_distribution(
    test: pd.DataFrame,
) -> None:
    """Print the operational routing distribution."""

    print("\nDECISION DISTRIBUTION")
    print("=" * 65)

    distribution = test["heuristic_decision"].value_counts()

    print(distribution.to_string())


def print_decision_quality(
    test: pd.DataFrame,
) -> None:
    """Show synthetic fraud prevalence inside each decision route."""

    print("\nDECISION QUALITY")
    print("=" * 65)

    quality = (
        test.groupby("heuristic_decision")[TARGET_COLUMN]
        .agg(
            records="count",
            fraud_records="sum",
            fraud_rate="mean",
        )
        .sort_index()
    )

    print(quality.to_string())


def print_rule_counts(
    rule_counts: Counter[str],
) -> None:
    """Print how often each policy rule fired."""

    print("\nRULE TRIGGER COUNTS")
    print("=" * 65)

    if not rule_counts:
        print("No rules were triggered.")
        return

    for rule_id, count in rule_counts.most_common():
        print(f"{rule_id:<40} {count}")


def print_largest_cancellation(
    test: pd.DataFrame,
) -> None:
    """Inspect the largest cancellation in the temporal test set."""

    largest = test.sort_values(
        "gross_value",
        ascending=False,
    ).iloc[0]

    print("\nLARGEST TEST CANCELLATION")
    print("=" * 65)

    print(f"Invoice:             {largest['InvoiceNo']}")

    print(f"Value:               £{largest['gross_value']:,.2f}")

    print(f"Exact reversal:      {largest['exact_reversal_ratio']}")

    print(f"Matched value ratio: {largest['matched_value_ratio']}")

    print(f"Heuristic raw score: {largest['heuristic_raw_score']}")

    print(f"Heuristic score:     {largest['heuristic_score']}")

    print(f"Hard block:          {largest['hard_block']}")

    print(f"Decision:            {largest['heuristic_decision']}")

    print(f"Rules:               {largest['triggered_rules']}")


def main() -> None:
    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            "Training data was not found. Run scripts/generate_training_data.py first."
        )

    frame = pd.read_csv(
        TRAINING_DATA_PATH,
        parse_dates=["event_time"],
    )

    splits = chronological_split(frame)

    test = splits.test.copy()

    engine = HeuristicEngine.from_yaml(POLICY_PATH)

    records = test.to_dict(orient="records")

    results = [engine.evaluate(record) for record in records]

    test["heuristic_raw_score"] = [result.raw_score for result in results]

    test["heuristic_score"] = [result.score for result in results]

    test["heuristic_decision"] = [result.decision for result in results]

    test["hard_block"] = [result.hard_block for result in results]

    test["triggered_rules"] = [
        "|".join(hit.rule_id for hit in result.rule_hits) for result in results
    ]

    review_threshold = engine.thresholds["manual_review_at"] / 100

    metrics = evaluate_probabilities(
        target=test[TARGET_COLUMN],
        probabilities=(test["heuristic_score"] / 100).to_numpy(),
        threshold=review_threshold,
    )

    rule_counts: Counter[str] = Counter()

    for result in results:
        rule_counts.update(hit.rule_id for hit in result.rule_hits)

    print("\nPOLICY")

    print("=" * 65)

    print(f"Name:                 {engine.policy['name']}")

    print(f"Version:              {engine.policy['version']}")

    print(f"Manual review at:     {engine.thresholds['manual_review_at']}")

    print(f"Restrict at:          {engine.thresholds['restrict_at']}")

    print_metrics(metrics)

    print_decision_distribution(test)

    print_decision_quality(test)

    print_rule_counts(rule_counts)

    print_largest_cancellation(test)

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    test.to_csv(
        RESULTS_PATH,
        index=False,
    )

    decision_distribution = test["heuristic_decision"].value_counts().to_dict()

    output = {
        "policy_name": (engine.policy["name"]),
        "policy_version": (engine.policy["version"]),
        "label_warning": ("Evaluation target is synthetic."),
        "manual_review_threshold": (engine.thresholds["manual_review_at"]),
        "restrict_threshold": (engine.thresholds["restrict_at"]),
        "metrics": metrics,
        "decision_distribution": {key: int(value) for key, value in decision_distribution.items()},
        "rule_trigger_counts": {key: int(value) for key, value in rule_counts.items()},
    }

    METRICS_PATH.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nARTIFACTS")
    print("=" * 65)

    print(f"Saved: {RESULTS_PATH}")

    print(f"Saved: {METRICS_PATH}")


if __name__ == "__main__":
    main()
