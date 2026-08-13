from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib

from refund_fraud.decision import (
    HybridDecisionEngine,
)
from refund_fraud.heuristics import (
    HeuristicEngine,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIRECTORY = PROJECT_ROOT / "artifacts"

CONFIG_DIRECTORY = PROJECT_ROOT / "config"

MODEL_PATH = ARTIFACT_DIRECTORY / "xgboost_pipeline.joblib"

MODEL_METRICS_PATH = ARTIFACT_DIRECTORY / "model_metrics.json"

HYBRID_METRICS_PATH = ARTIFACT_DIRECTORY / "hybrid_metrics.json"

POLICY_PATH = CONFIG_DIRECTORY / "heuristics.yaml"


@dataclass(frozen=True)
class ScoringRuntime:
    """Loaded model, policy and frozen decision configuration."""

    engine: HybridDecisionEngine

    manual_review_threshold: float

    model_version: str

    policy_name: str

    policy_version: str

    decision_policy_version: str


def calculate_file_sha256(
    path: Path,
) -> str:
    """Calculate a stable artifact fingerprint."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(
    path: Path,
) -> dict:
    """Read one required JSON artifact."""

    return json.loads(path.read_text(encoding="utf-8"))


def validate_runtime_files() -> None:
    """Fail readiness if a required artifact is unavailable."""

    required_paths = [
        MODEL_PATH,
        MODEL_METRICS_PATH,
        HYBRID_METRICS_PATH,
        POLICY_PATH,
    ]

    missing_paths = [str(path) for path in required_paths if not path.exists()]

    if missing_paths:
        raise FileNotFoundError(f"Required runtime files are missing: {missing_paths}")


@lru_cache(maxsize=1)
def load_scoring_runtime() -> ScoringRuntime:
    """Load and cache all production-demo scoring assets."""

    validate_runtime_files()

    model = joblib.load(MODEL_PATH)

    model_metrics = read_json(MODEL_METRICS_PATH)

    hybrid_metrics = read_json(HYBRID_METRICS_PATH)

    heuristic_engine = HeuristicEngine.from_yaml(POLICY_PATH)

    model_reference_threshold = float(model_metrics["xgboost"]["threshold"])

    manual_review_threshold = float(hybrid_metrics["manual_review_threshold"])

    model_weight = float(hybrid_metrics["model_weight"])

    heuristic_weight = float(hybrid_metrics["heuristic_weight"])

    restrict_threshold = float(hybrid_metrics["restrict_threshold"])

    engine = HybridDecisionEngine(
        model=model,
        heuristic_engine=(heuristic_engine),
        model_reference_threshold=(model_reference_threshold),
        model_weight=model_weight,
        heuristic_weight=(heuristic_weight),
        restrict_threshold=(restrict_threshold),
    )

    model_fingerprint = calculate_file_sha256(MODEL_PATH)[:12]

    model_version = f"xgboost-{model_fingerprint}"

    return ScoringRuntime(
        engine=engine,
        manual_review_threshold=(manual_review_threshold),
        model_version=model_version,
        policy_name=(heuristic_engine.policy["name"]),
        policy_version=str(heuristic_engine.policy["version"]),
        decision_policy_version=("hybrid-controller-1.0.0"),
    )


def clear_runtime_cache() -> None:
    """Clear cached assets for tests or controlled reloads."""

    load_scoring_runtime.cache_clear()
