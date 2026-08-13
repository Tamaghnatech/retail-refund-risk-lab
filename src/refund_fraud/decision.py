from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from refund_fraud.heuristics import (
    HeuristicEngine,
    HeuristicResult,
)
from refund_fraud.simulation import MODEL_FEATURES


@dataclass(frozen=True)
class HybridScore:
    model_output: float
    model_evidence: float
    heuristic_score: float
    heuristic_raw_score: float
    hybrid_score: float
    hard_block: bool
    triggered_rules: tuple[str, ...]


@dataclass(frozen=True)
class HybridDecision:
    action: str
    reason: str
    score: HybridScore


class HybridDecisionEngine:
    """Combine learned model evidence with deterministic policy."""

    def __init__(
        self,
        model: Any,
        heuristic_engine: HeuristicEngine,
        model_reference_threshold: float,
        model_weight: float = 0.72,
        heuristic_weight: float = 0.28,
        restrict_threshold: float = 70.0,
    ) -> None:
        if model_reference_threshold <= 0:
            raise ValueError("Model reference threshold must be positive.")

        if not np.isclose(
            model_weight + heuristic_weight,
            1.0,
        ):
            raise ValueError("Hybrid weights must sum to one.")

        self.model = model
        self.heuristic_engine = heuristic_engine

        self.model_reference_threshold = model_reference_threshold

        self.model_weight = model_weight
        self.heuristic_weight = heuristic_weight

        self.restrict_threshold = restrict_threshold

    def normalize_model_output(
        self,
        model_output: float,
    ) -> float:
        """Convert raw XGBoost output into decision evidence.

        The validation threshold maps to 50 evidence points.
        This is not presented as a calibrated fraud probability.
        """

        normalized = model_output / self.model_reference_threshold * 50

        return float(
            np.clip(
                normalized,
                0,
                100,
            )
        )

    def score(
        self,
        record: dict[str, Any],
    ) -> HybridScore:
        """Produce decomposed model, heuristic and hybrid evidence."""

        missing_features = [feature for feature in MODEL_FEATURES if feature not in record]

        if missing_features:
            raise KeyError(f"Required model features are missing: {missing_features}")

        feature_frame = pd.DataFrame([{feature: record[feature] for feature in MODEL_FEATURES}])

        model_output = float(self.model.predict_proba(feature_frame)[0, 1])

        model_evidence = self.normalize_model_output(model_output)

        heuristic_result: HeuristicResult = self.heuristic_engine.evaluate(record)

        hybrid_score = (
            self.model_weight * model_evidence + self.heuristic_weight * heuristic_result.raw_score
        )

        hybrid_score = float(
            np.clip(
                hybrid_score,
                0,
                100,
            )
        )

        return HybridScore(
            model_output=model_output,
            model_evidence=model_evidence,
            heuristic_score=(heuristic_result.score),
            heuristic_raw_score=(heuristic_result.raw_score),
            hybrid_score=hybrid_score,
            hard_block=(heuristic_result.hard_block),
            triggered_rules=tuple(hit.rule_id for hit in heuristic_result.rule_hits),
        )

    def decide(
        self,
        record: dict[str, Any],
        manual_review_threshold: float,
    ) -> HybridDecision:
        """Route one refund request to an operational action."""

        score = self.score(record)

        if score.hard_block:
            action = "RESTRICT"

            reason = "A deterministic hard-block rule fired."

        elif score.hybrid_score >= self.restrict_threshold and score.heuristic_raw_score >= 25:
            action = "RESTRICT"

            reason = "High model evidence was corroborated by deterministic risk signals."

        elif score.hybrid_score >= manual_review_threshold:
            action = "MANUAL_REVIEW"

            reason = "Combined evidence exceeded the manual-review threshold."

        else:
            action = "APPROVE"

            reason = "Combined evidence remained below the manual-review threshold."

        return HybridDecision(
            action=action,
            reason=reason,
            score=score,
        )
