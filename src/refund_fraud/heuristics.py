from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

Operator = Callable[
    [Any, Any],
    bool,
]


OPERATORS: dict[str, Operator] = {
    "eq": lambda actual, expected: actual == expected,
    "ne": lambda actual, expected: actual != expected,
    "gt": lambda actual, expected: actual > expected,
    "gte": lambda actual, expected: actual >= expected,
    "lt": lambda actual, expected: actual < expected,
    "lte": lambda actual, expected: actual <= expected,
    "in": lambda actual, expected: actual in expected,
}


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    description: str
    points: float
    hard_block: bool


@dataclass(frozen=True)
class HeuristicResult:
    raw_score: float
    score: float
    decision: str
    hard_block: bool
    rule_hits: tuple[RuleHit, ...]


class HeuristicEngine:
    """Versioned deterministic refund-risk policy."""

    def __init__(
        self,
        configuration: dict[str, Any],
    ) -> None:
        self.configuration = configuration

        self.policy = configuration["policy"]

        self.thresholds = configuration["thresholds"]

        self.rules = configuration["rules"]

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
    ) -> HeuristicEngine:
        """Create an engine from a versioned YAML policy."""

        with Path(path).open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = yaml.safe_load(file)

        return cls(configuration)

    @staticmethod
    def condition_matches(
        condition: dict[str, Any],
        record: dict[str, Any],
    ) -> bool:
        """Evaluate one condition against an event."""

        field = condition["field"]
        operator_name = condition["operator"]
        expected = condition["value"]

        if field not in record:
            raise KeyError(f"Required field is missing: {field}")

        if operator_name not in OPERATORS:
            raise ValueError(f"Unsupported rule operator: {operator_name}")

        actual = record[field]

        if actual is None:
            return False

        if isinstance(
            actual,
            (float, np.floating),
        ) and np.isnan(actual):
            return False

        return bool(
            OPERATORS[operator_name](
                actual,
                expected,
            )
        )

    def rule_matches(
        self,
        rule: dict[str, Any],
        record: dict[str, Any],
    ) -> bool:
        """Evaluate all conditions belonging to a rule."""

        results = [
            self.condition_matches(
                condition,
                record,
            )
            for condition in rule["conditions"]
        ]

        match_type = rule.get(
            "match",
            "all",
        )

        if match_type == "all":
            return all(results)

        if match_type == "any":
            return any(results)

        raise ValueError(f"Unsupported match type: {match_type}")

    def evaluate(
        self,
        record: dict[str, Any],
    ) -> HeuristicResult:
        """Return raw score, clipped score and explanation."""

        hits: list[RuleHit] = []

        for rule in self.rules:
            if self.rule_matches(
                rule,
                record,
            ):
                hits.append(
                    RuleHit(
                        rule_id=rule["id"],
                        description=rule["description"],
                        points=float(rule["points"]),
                        hard_block=bool(
                            rule.get(
                                "hard_block",
                                False,
                            )
                        ),
                    )
                )

        raw_score = float(sum(hit.points for hit in hits))

        score = float(
            np.clip(
                raw_score,
                0,
                100,
            )
        )

        hard_block = any(hit.hard_block for hit in hits)

        if hard_block or score >= self.thresholds["restrict_at"]:
            decision = "RESTRICT"

        elif score >= self.thresholds["manual_review_at"]:
            decision = "MANUAL_REVIEW"

        else:
            decision = "APPROVE"

        return HeuristicResult(
            raw_score=raw_score,
            score=score,
            decision=decision,
            hard_block=hard_block,
            rule_hits=tuple(hits),
        )
