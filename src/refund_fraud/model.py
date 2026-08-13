from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from refund_fraud.simulation import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
)

TARGET_COLUMN = "is_synthetic_fraud"


@dataclass
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> DatasetSplits:
    """Split data chronologically to imitate future deployment."""

    ordered = frame.sort_values(
        [
            "event_time",
            "InvoiceNo",
        ]
    ).reset_index(drop=True)

    train_end = int(len(ordered) * train_fraction)

    validation_end = int(len(ordered) * (train_fraction + validation_fraction))

    train = ordered.iloc[:train_end].copy()

    validation = ordered.iloc[train_end:validation_end].copy()

    test = ordered.iloc[validation_end:].copy()

    for name, split in {
        "train": train,
        "validation": validation,
        "test": test,
    }.items():
        if split.empty:
            raise ValueError(f"{name} split is empty.")

        if split[TARGET_COLUMN].nunique() < 2:
            raise ValueError(f"{name} split does not contain both classes.")

    return DatasetSplits(
        train=train,
        validation=validation,
        test=test,
    )


def build_preprocessor(
    scale_numeric: bool,
) -> ColumnTransformer:
    """Build preprocessing without using identifiers or label metadata."""

    numeric_steps: list[tuple[str, object]] = [
        (
            "imputer",
            SimpleImputer(strategy="median"),
        )
    ]

    if scale_numeric:
        numeric_steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_logistic_pipeline() -> Pipeline:
    """Create an interpretable class-balanced baseline."""

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(scale_numeric=True),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(
    positive_class_weight: float,
) -> Pipeline:
    """Create the gradient-boosted fraud scorer scorer."""

    classifier = XGBClassifier(
        n_estimators=350,
        max_depth=4,
        learning_rate=0.04,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.20,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=positive_class_weight,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(scale_numeric=False),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


def calculate_positive_class_weight(
    target: pd.Series,
) -> float:
    """Calculate imbalance weight from training data only."""

    positive_count = int(target.sum())

    negative_count = int(len(target) - positive_count)

    if positive_count == 0:
        raise ValueError("Training target has no positive records.")

    return negative_count / positive_count


def select_f2_threshold(
    target: pd.Series,
    probabilities: np.ndarray,
) -> float:
    """Choose a validation threshold favouring recall.

    F2 weights recall more heavily than precision.
    """

    precision, recall, thresholds = precision_recall_curve(
        target,
        probabilities,
    )

    precision = precision[:-1]
    recall = recall[:-1]

    beta_squared = 4.0

    f2_scores = (
        (1 + beta_squared) * precision * recall / (beta_squared * precision + recall + 1e-12)
    )

    best_index = int(np.nanargmax(f2_scores))

    return float(thresholds[best_index])


def evaluate_probabilities(
    target: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Evaluate ranking quality and threshold behaviour."""

    predictions = (probabilities >= threshold).astype(int)

    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        target,
        predictions,
        labels=[0, 1],
    ).ravel()

    top_count = max(
        1,
        int(np.ceil(len(target) * 0.05)),
    )

    ranked_indices = np.argsort(probabilities)[::-1]

    top_indices = ranked_indices[:top_count]

    precision_at_top_five_percent = float(target.iloc[top_indices].mean())

    return {
        "roc_auc": float(
            roc_auc_score(
                target,
                probabilities,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                target,
                probabilities,
            )
        ),
        "threshold": float(threshold),
        "precision": float(
            precision_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                target,
                predictions,
            )
        ),
        "review_rate": float(predictions.mean()),
        "precision_at_top_5_percent": (precision_at_top_five_percent),
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_negative": int(true_negative),
    }


def feature_matrix(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Return only approved model features."""

    return frame[MODEL_FEATURES].copy()
