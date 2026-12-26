"""Unit tests for the safe metadata filtering engine."""

from __future__ import annotations

import pytest

from backend.retrieval.filters import (
    FilterCondition,
    FilterValidationError,
    LogicalFilter,
    matches_filter,
    validate_filter,
)


def test_metadata_filter_operators_and_nesting() -> None:
    meta = {
        "document_id": "doc_1",
        "file_type": "pdf",
        "page_number": 3,
        "category": "engineering",
        "score_tag": 0.85,
    }

    assert matches_filter(meta, None) is True
    assert matches_filter(meta, {"file_type": "pdf"}) is True
    assert matches_filter(meta, {"file_type": {"$ne": "txt"}}) is True
    assert matches_filter(meta, {"page_number": {"$gt": 2, "$lte": 3}}) is True
    assert matches_filter(meta, {"page_number": {"$lt": 3}}) is False
    assert matches_filter(meta, {"category": {"$in": ["engineering", "science"]}}) is True
    assert matches_filter(meta, {"category": {"$not_in": ["hr", "legal"]}}) is True

    nested = {
        "$and": [
            {"file_type": "pdf"},
            {"$or": [{"page_number": {"$gte": 5}}, {"category": "engineering"}]},
        ]
    }
    assert matches_filter(meta, nested) is True

    typed = LogicalFilter(
        "$and",
        (
            FilterCondition("file_type", "eq", "pdf"),
            FilterCondition("page_number", "gte", 2),
        ),
    )
    assert matches_filter(meta, typed) is True

    # Missing metadata field returns False safely
    assert matches_filter({"file_type": "txt"}, {"page_number": {"$gte": 1}}) is False


@pytest.mark.parametrize(
    "bad_filter",
    [
        {},
        {"$invalid": []},
        {"$and": []},
        {"$or": "not-a-list"},
        {"file_type": {"$regex_eval": ".*"}},
        {"file_type": {"$in": "not-a-list"}},
        {"file_type": {}},
        "not-a-dict",
    ],
)
def test_invalid_filters_raise_validation_error(bad_filter: object) -> None:
    with pytest.raises(FilterValidationError):
        validate_filter(bad_filter)  # type: ignore[arg-type]


def test_matches_filter_validate_flag_regression() -> None:
    meta = {"file_type": "pdf", "page_number": 2}
    flt = {"file_type": "pdf", "page_number": {"$gte": 2}}
    assert matches_filter(meta, flt, validate=True) is True
    assert matches_filter(meta, flt, validate=False) is True

    with pytest.raises(FilterValidationError):
        matches_filter(meta, {"file_type": {"$bad": "pdf"}}, validate=True)


def test_malformed_nested_and_typed_filters() -> None:
    with pytest.raises(FilterValidationError):
        validate_filter({"$and": [{"file_type": "pdf"}, {"$bad": 1}]})
    with pytest.raises(FilterValidationError):
        validate_filter({"page_number": {"$gt": None}})
    with pytest.raises(FilterValidationError):
        FilterCondition("page_number", "$gte", None)
    with pytest.raises(FilterValidationError):
        LogicalFilter("$and", ())
    with pytest.raises(FilterValidationError):
        LogicalFilter("$and", ("not-a-filter",))  # type: ignore[arg-type]
