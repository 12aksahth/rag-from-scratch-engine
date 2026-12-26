"""Safe, reusable metadata filtering engine without eval()."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class FilterValidationError(ValueError):
    """Raised when a metadata filter expression is malformed or uses invalid operators."""


VALID_FIELD_OPS = frozenset({"$eq", "$ne", "$gt", "$lt", "$gte", "$lte", "$in", "$not_in", "$nin"})
VALID_ORDER_OPS = frozenset({"$gt", "$lt", "$gte", "$lte"})
VALID_LOGICAL_OPS = frozenset({"$and", "$or"})


@dataclass(frozen=True)
class FilterCondition:
    """Typed single-field metadata predicate."""

    field: str
    op: str
    value: Any

    def __post_init__(self) -> None:
        if not self.field or not isinstance(self.field, str):
            raise FilterValidationError("FilterCondition.field must be a non-empty string.")
        if not isinstance(self.op, str) or not self.op:
            raise FilterValidationError("FilterCondition.op must be a non-empty string.")
        op_key = self.op if self.op.startswith("$") else f"${self.op}"
        if op_key not in VALID_FIELD_OPS:
            raise FilterValidationError(
                f"Unsupported filter operator {self.op!r}. Expected one of {sorted(VALID_FIELD_OPS)}."
            )
        if op_key in {"$in", "$not_in", "$nin"} and (
            isinstance(self.value, (str, bytes)) or not isinstance(self.value, Sequence)
        ):
            raise FilterValidationError(f"Operator {op_key} requires a sequence value.")
        if op_key in VALID_ORDER_OPS and self.value is None:
            raise FilterValidationError(f"Ordering operator {op_key} does not accept None.")
        object.__setattr__(self, "op", op_key)


@dataclass(frozen=True)
class LogicalFilter:
    """Typed logical combinator ($and / $or) over nested filter expressions."""

    op: str
    conditions: tuple[FilterExpression, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or not self.op:
            raise FilterValidationError("LogicalFilter.op must be a non-empty string.")
        op_key = self.op if self.op.startswith("$") else f"${self.op}"
        if op_key not in VALID_LOGICAL_OPS:
            raise FilterValidationError(
                f"Unsupported logical operator {self.op!r}. Expected '$and' or '$or'."
            )
        if (
            isinstance(self.conditions, (str, bytes))
            or not isinstance(self.conditions, Sequence)
            or not self.conditions
        ):
            raise FilterValidationError(f"Logical filter {op_key} requires at least one condition.")
        object.__setattr__(self, "op", op_key)
        for cond in self.conditions:
            validate_filter(cond)


FilterExpression = Mapping[str, Any] | FilterCondition | LogicalFilter


def validate_filter(filter_spec: FilterExpression | None) -> None:
    """Validate a metadata filter expression recursively."""
    if filter_spec is None:
        return
    if isinstance(filter_spec, FilterCondition):
        if not filter_spec.field or not isinstance(filter_spec.field, str):
            raise FilterValidationError("FilterCondition.field must be a non-empty string.")
        if filter_spec.op not in VALID_FIELD_OPS:
            raise FilterValidationError(
                f"Unsupported filter operator {filter_spec.op!r}. "
                f"Expected one of {sorted(VALID_FIELD_OPS)}."
            )
        if filter_spec.op in {"$in", "$not_in", "$nin"} and (
            isinstance(filter_spec.value, (str, bytes))
            or not isinstance(filter_spec.value, Sequence)
        ):
            raise FilterValidationError(f"Operator {filter_spec.op} requires a sequence value.")
        if filter_spec.op in VALID_ORDER_OPS and filter_spec.value is None:
            raise FilterValidationError(f"Ordering operator {filter_spec.op} does not accept None.")
        return
    if isinstance(filter_spec, LogicalFilter):
        if filter_spec.op not in VALID_LOGICAL_OPS:
            raise FilterValidationError(
                f"Unsupported logical operator {filter_spec.op!r}. Expected '$and' or '$or'."
            )
        if (
            isinstance(filter_spec.conditions, (str, bytes))
            or not isinstance(filter_spec.conditions, Sequence)
            or len(filter_spec.conditions) == 0
        ):
            raise FilterValidationError(
                f"Logical filter {filter_spec.op} requires at least one condition."
            )
        for cond in filter_spec.conditions:
            validate_filter(cond)
        return
    if not isinstance(filter_spec, Mapping):
        raise FilterValidationError(
            f"Filter expression must be a mapping or Filter object, got {type(filter_spec).__name__}."
        )
    if not filter_spec:
        raise FilterValidationError("Filter mapping must not be empty.")

    for key, val in filter_spec.items():
        if not isinstance(key, str) or not key:
            raise FilterValidationError("Filter keys must be non-empty strings.")
        if key in VALID_LOGICAL_OPS:
            if isinstance(val, (str, bytes)) or not isinstance(val, Sequence) or len(val) == 0:
                raise FilterValidationError(
                    f"Logical operator {key!r} requires a non-empty list of sub-filters."
                )
            for sub in val:
                validate_filter(sub)
        elif key.startswith("$"):
            raise FilterValidationError(f"Unknown top-level operator {key!r}.")
        elif isinstance(val, Mapping):
            if not val:
                raise FilterValidationError(
                    f"Operator mapping for field {key!r} must not be empty."
                )
            for op, target in val.items():
                if op not in VALID_FIELD_OPS:
                    raise FilterValidationError(
                        f"Unsupported operator {op!r} for field {key!r}. "
                        f"Expected one of {sorted(VALID_FIELD_OPS)}."
                    )
                if op in {"$in", "$not_in", "$nin"} and (
                    isinstance(target, (str, bytes)) or not isinstance(target, Sequence)
                ):
                    raise FilterValidationError(
                        f"Operator {op!r} for field {key!r} requires a sequence."
                    )
                if op in VALID_ORDER_OPS and target is None:
                    raise FilterValidationError(
                        f"Ordering operator {op!r} for field {key!r} does not accept None."
                    )


def _eval_field_op(actual: Any, op: str, expected: Any) -> bool:
    if op == "$eq":
        return bool(actual == expected)
    if op == "$ne":
        return bool(actual != expected)
    if op == "$in":
        return actual in expected
    if op in {"$not_in", "$nin"}:
        return actual not in expected
    try:
        if op == "$gt":
            return bool(actual > expected)
        if op == "$lt":
            return bool(actual < expected)
        if op == "$gte":
            return bool(actual >= expected)
        if op == "$lte":
            return bool(actual <= expected)
    except TypeError:
        return False
    raise FilterValidationError(f"Unsupported operator {op!r}.")


def matches_filter(
    metadata: Mapping[str, Any],
    filter_spec: FilterExpression | None,
    *,
    validate: bool = True,
) -> bool:
    """Evaluate whether `metadata` satisfies `filter_spec` without eval().

    Callers scanning many documents can call ``validate_filter(filter_spec)``
    once upfront and pass ``validate=False`` to avoid redundant validation.
    """
    if filter_spec is None:
        return True
    if validate:
        validate_filter(filter_spec)

    if isinstance(filter_spec, FilterCondition):
        if filter_spec.field not in metadata:
            return False
        return _eval_field_op(metadata[filter_spec.field], filter_spec.op, filter_spec.value)

    if isinstance(filter_spec, LogicalFilter):
        if filter_spec.op == "$and":
            return all(matches_filter(metadata, c, validate=False) for c in filter_spec.conditions)
        return any(matches_filter(metadata, c, validate=False) for c in filter_spec.conditions)

    # Mapping expression: all top-level keys are implicitly ANDed
    for key, val in filter_spec.items():
        if key == "$and":
            if not all(matches_filter(metadata, sub, validate=False) for sub in val):
                return False
        elif key == "$or":
            if not any(matches_filter(metadata, sub, validate=False) for sub in val):
                return False
        else:
            if key not in metadata:
                return False
            actual = metadata[key]
            if isinstance(val, Mapping):
                for op, target in val.items():
                    if not _eval_field_op(actual, op, target):
                        return False
            else:
                if actual != val:
                    return False
    return True
