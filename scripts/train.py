from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))


from refund_fraud.model import (
    TARGET_COLUMN,
    build_logistic_pipeline,
    build_xgboost_pipeline,
    calculate_positive_class_weight,
    chronological_split,
    evaluate_probabilities,
    feature_matrix,
    select_f2_threshold,
)

TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "refund_fraud_training.csv"

ARTIFACT_DIRECTORY = PROJECT_ROOT / "artifacts"

LOGISTIC_MODEL_PATH = ARTIFACT_DIRECTORY / "logistic_pipeline.joblib"

XGBOOST_MODEL_PATH = ARTIFACT_DIRECTORY / "xgboost_pipeline.joblib"

METRICS_PATH = ARTIFACT_DIRECTORY / "model_metrics.json"

PREDICTIONS_PATH = ARTIFACT_DIRECTORY / "test_predictions.csv"

FEATURE_IMPORTANCE_PATH = ARTIFACT_DIRECTORY / "feature_importance.csv"


def print_split_profile(
    name: str,
    frame: pd.DataFrame,
) -> None:
    print(f"\n{name.upper()} SPLIT")
    print("-" * 65)
    print(f"Rows:       {len(frame):,}")
    print(f"Fraud rows: {frame[TARGET_COLUMN].sum():,}")
    print(f"Fraud rate: {frame[TARGET_COLUMN].mean():.2%}")
    print(f"Start:      {frame['event_time'].min()}")
    print(f"End:        {frame['event_time'].max()}")


def print_metrics(
    model_name: str,
    metrics: dict[str, float | int],
) -> None:
    print(f"\n{model_name.upper()} TEST METRICS")
    print("=" * 65)

    metric_order = [
        "roc_auc",
        "pr_auc",
        "threshold",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "review_rate",
        "precision_at_top_5_percent",
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ]

    for metric in metric_order:
        value = metrics[metric]

        if isinstance(value, float):
            print(f"{metric:<30} {value:.4f}")
        else:
            print(f"{metric:<30} {value}")


def save_feature_importance(
    model,
) -> None:
    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": (classifier.feature_importances_),
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        FEATURE_IMPORTANCE_PATH,
        index=False,
    )

    print("\nTOP 15 XGBOOST FEATURES")
    print("=" * 65)

    print(importance.head(15).to_string(index=False))


def main() -> None:
    ARTIFACT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = pd.read_csv(
        TRAINING_DATA_PATH,
        parse_dates=["event_time"],
    )

    splits = chronological_split(frame)

    print_split_profile(
        "train",
        splits.train,
    )

    print_split_profile(
        "validation",
        splits.validation,
    )

    print_split_profile(
        "test",
        splits.test,
    )

    train_features = feature_matrix(splits.train)

    validation_features = feature_matrix(splits.validation)

    test_features = feature_matrix(splits.test)

    train_target = splits.train[TARGET_COLUMN]

    validation_target = splits.validation[TARGET_COLUMN]

    test_target = splits.test[TARGET_COLUMN]

    positive_class_weight = calculate_positive_class_weight(train_target)

    print(f"\nPositive class weight: {positive_class_weight:.2f}")

    logistic_model = build_logistic_pipeline()

    logistic_model.fit(
        train_features,
        train_target,
    )

    logistic_validation_probability = logistic_model.predict_proba(validation_features)[:, 1]

    logistic_threshold = select_f2_threshold(
        validation_target,
        logistic_validation_probability,
    )

    logistic_test_probability = logistic_model.predict_proba(test_features)[:, 1]

    logistic_metrics = evaluate_probabilities(
        test_target,
        logistic_test_probability,
        logistic_threshold,
    )

    xgboost_model = build_xgboost_pipeline(positive_class_weight)

    xgboost_model.fit(
        train_features,
        train_target,
    )

    xgboost_validation_probability = xgboost_model.predict_proba(validation_features)[:, 1]

    xgboost_threshold = select_f2_threshold(
        validation_target,
        xgboost_validation_probability,
    )

    xgboost_test_probability = xgboost_model.predict_proba(test_features)[:, 1]

    xgboost_metrics = evaluate_probabilities(
        test_target,
        xgboost_test_probability,
        xgboost_threshold,
    )

    joblib.dump(
        logistic_model,
        LOGISTIC_MODEL_PATH,
    )

    joblib.dump(
        xgboost_model,
        XGBOOST_MODEL_PATH,
    )

    metrics = {
        "dataset": ("refund_fraud_semi_synthetic_v1"),
        "target": TARGET_COLUMN,
        "label_warning": ("Fraud labels are synthetic."),
        "positive_class_weight": (positive_class_weight),
        "logistic_regression": (logistic_metrics),
        "xgboost": (xgboost_metrics),
    }

    METRICS_PATH.write_text(
        json.dumps(
            metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    predictions = splits.test[
        [
            "InvoiceNo",
            "event_time",
            TARGET_COLUMN,
            "synthetic_scenario",
        ]
    ].copy()

    predictions["logistic_probability"] = logistic_test_probability

    predictions["xgboost_probability"] = xgboost_test_probability

    predictions["xgboost_prediction"] = (xgboost_test_probability >= xgboost_threshold).astype(int)

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print_metrics(
        "logistic regression",
        logistic_metrics,
    )

    print_metrics(
        "xgboost",
        xgboost_metrics,
    )

    save_feature_importance(xgboost_model)

    print("\nARTIFACTS")
    print("=" * 65)
    print(f"Saved: {LOGISTIC_MODEL_PATH}")
    print(f"Saved: {XGBOOST_MODEL_PATH}")
    print(f"Saved: {METRICS_PATH}")
    print(f"Saved: {PREDICTIONS_PATH}")
    print(f"Saved: {FEATURE_IMPORTANCE_PATH}")


if __name__ == "__main__":
    main()
