from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(SOURCE_DIRECTORY),
    )


from refund_fraud.decision import (
    HybridDecisionEngine,
)
from refund_fraud.heuristics import (
    HeuristicEngine,
)
from refund_fraud.model import (
    TARGET_COLUMN,
    chronological_split,
    evaluate_probabilities,
    select_f2_threshold,
)

TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "refund_fraud_training.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "xgboost_pipeline.joblib"

MODEL_METRICS_PATH = PROJECT_ROOT / "artifacts" / "model_metrics.json"

POLICY_PATH = PROJECT_ROOT / "config" / "heuristics.yaml"

RESULTS_PATH = PROJECT_ROOT / "artifacts" / "hybrid_test_results.csv"

HYBRID_METRICS_PATH = PROJECT_ROOT / "artifacts" / "hybrid_metrics.json"


def score_frame(
    frame: pd.DataFrame,
    engine: HybridDecisionEngine,
) -> pd.DataFrame:
    """Score every record while preserving score decomposition."""

    scored = frame.copy()

    records = scored.to_dict(orient="records")

    scores = [engine.score(record) for record in records]

    scored["model_output"] = [score.model_output for score in scores]

    scored["model_evidence"] = [score.model_evidence for score in scores]

    scored["heuristic_score"] = [score.heuristic_score for score in scores]

    scored["heuristic_raw_score"] = [score.heuristic_raw_score for score in scores]

    scored["hybrid_score"] = [score.hybrid_score for score in scores]

    scored["hard_block"] = [score.hard_block for score in scores]

    scored["triggered_rules"] = ["|".join(score.triggered_rules) for score in scores]

    return scored


def assign_decisions(
    frame: pd.DataFrame,
    manual_review_threshold: float,
    restrict_threshold: float,
) -> pd.Series:
    """Apply operational routing after hybrid scoring."""

    hard_block = frame["hard_block"]

    corroborated_restriction = frame["hybrid_score"].ge(restrict_threshold) & frame[
        "heuristic_raw_score"
    ].ge(25)

    manual_review = frame["hybrid_score"].ge(manual_review_threshold)

    decisions = np.select(
        [
            hard_block,
            corroborated_restriction,
            manual_review,
        ],
        [
            "RESTRICT",
            "RESTRICT",
            "MANUAL_REVIEW",
        ],
        default="APPROVE",
    )

    return pd.Series(
        decisions,
        index=frame.index,
    )


def print_metrics(
    metrics: dict[str, float | int],
) -> None:
    """Print test metrics consistently."""

    print("\nHYBRID TEST METRICS")
    print("=" * 65)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric:<30} {value:.4f}")
        else:
            print(f"{metric:<30} {value}")


def print_decision_distribution(
    test: pd.DataFrame,
) -> None:
    """Print operational routing volume."""

    print("\nDECISION DISTRIBUTION")
    print("=" * 65)

    distribution = test["hybrid_decision"].value_counts()

    print(distribution.to_string())


def print_decision_quality(
    test: pd.DataFrame,
) -> None:
    """Print synthetic fraud prevalence in each route."""

    print("\nDECISION QUALITY")
    print("=" * 65)

    quality = (
        test.groupby("hybrid_decision")[TARGET_COLUMN]
        .agg(
            records="count",
            fraud_records="sum",
            fraud_rate="mean",
        )
        .sort_index()
    )

    print(quality.to_string())


def print_largest_cancellation(
    test: pd.DataFrame,
) -> None:
    """Inspect the exact-reversal protection case."""

    largest = test.sort_values(
        "gross_value",
        ascending=False,
    ).iloc[0]

    print("\nLARGEST TEST CANCELLATION")
    print("=" * 65)

    print(f"Invoice:             {largest['InvoiceNo']}")

    print(f"Value:               £{largest['gross_value']:,.2f}")

    print(f"Exact reversal:      {largest['exact_reversal_ratio']}")

    print(f"Model output:        {largest['model_output']:.4f}")

    print(f"Model evidence:      {largest['model_evidence']:.2f}")

    print(f"Heuristic raw score: {largest['heuristic_raw_score']:.2f}")

    print(f"Hybrid score:        {largest['hybrid_score']:.2f}")

    print(f"Hard block:          {largest['hard_block']}")

    print(f"Decision:            {largest['hybrid_decision']}")

    print(f"Rules:               {largest['triggered_rules']}")


def main() -> None:
    required_files = [
        TRAINING_DATA_PATH,
        MODEL_PATH,
        MODEL_METRICS_PATH,
        POLICY_PATH,
    ]

    missing_files = [path for path in required_files if not path.exists()]

    if missing_files:
        raise FileNotFoundError(f"Required files are missing: {missing_files}")

    frame = pd.read_csv(
        TRAINING_DATA_PATH,
        parse_dates=["event_time"],
    )

    splits = chronological_split(frame)

    model = joblib.load(MODEL_PATH)

    model_metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))

    model_reference_threshold = float(model_metrics["xgboost"]["threshold"])

    heuristic_engine = HeuristicEngine.from_yaml(POLICY_PATH)

    engine = HybridDecisionEngine(
        model=model,
        heuristic_engine=(heuristic_engine),
        model_reference_threshold=(model_reference_threshold),
        model_weight=0.72,
        heuristic_weight=0.28,
        restrict_threshold=70.0,
    )

    print("\nHYBRID CONFIGURATION")
    print("=" * 65)

    print(f"Model reference threshold: {model_reference_threshold:.4f}")

    print(f"Model weight:              {engine.model_weight:.2f}")

    print(f"Heuristic weight:          {engine.heuristic_weight:.2f}")

    print(f"Restriction threshold:     {engine.restrict_threshold:.2f}")

    validation = score_frame(
        splits.validation,
        engine,
    )

    validation_threshold = (
        select_f2_threshold(
            target=validation[TARGET_COLUMN],
            probabilities=(validation["hybrid_score"] / 100).to_numpy(),
        )
        * 100
    )

    print(f"Manual-review threshold:   {validation_threshold:.2f}")

    test = score_frame(
        splits.test,
        engine,
    )

    test["hybrid_decision"] = assign_decisions(
        frame=test,
        manual_review_threshold=(validation_threshold),
        restrict_threshold=(engine.restrict_threshold),
    )

    metrics = evaluate_probabilities(
        target=test[TARGET_COLUMN],
        probabilities=(test["hybrid_score"] / 100).to_numpy(),
        threshold=(validation_threshold / 100),
    )

    operational_flag = (
        test["hybrid_decision"]
        .isin(
            [
                "MANUAL_REVIEW",
                "RESTRICT",
            ]
        )
        .astype(int)
    )

    test["operational_flag"] = operational_flag

    flagged = test.loc[test["operational_flag"].eq(1)]

    approved = test.loc[test["operational_flag"].eq(0)]

    operational_summary = {
        "flagged_records": len(flagged),
        "approved_records": len(approved),
        "flagged_fraud_records": int(flagged[TARGET_COLUMN].sum()),
        "approved_fraud_records": int(approved[TARGET_COLUMN].sum()),
        "operational_review_rate": float(operational_flag.mean()),
    }

    print_metrics(metrics)

    print_decision_distribution(test)

    print_decision_quality(test)

    print("\nOPERATIONAL SUMMARY")
    print("=" * 65)

    for name, value in operational_summary.items():
        if isinstance(value, float):
            print(f"{name:<30} {value:.4f}")
        else:
            print(f"{name:<30} {value}")

    print_largest_cancellation(test)

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    test.to_csv(
        RESULTS_PATH,
        index=False,
    )

    decision_distribution = test["hybrid_decision"].value_counts().to_dict()

    output = {
        "system": ("xgboost_plus_heuristics"),
        "label_warning": ("Evaluation target is synthetic."),
        "model_reference_threshold": (model_reference_threshold),
        "manual_review_threshold": (validation_threshold),
        "restrict_threshold": (engine.restrict_threshold),
        "model_weight": (engine.model_weight),
        "heuristic_weight": (engine.heuristic_weight),
        "metrics": metrics,
        "operational_summary": (operational_summary),
        "decision_distribution": {key: int(value) for key, value in decision_distribution.items()},
    }

    HYBRID_METRICS_PATH.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nARTIFACTS")
    print("=" * 65)

    print(f"Saved: {RESULTS_PATH}")

    print(f"Saved: {HYBRID_METRICS_PATH}")


if __name__ == "__main__":
    main()
