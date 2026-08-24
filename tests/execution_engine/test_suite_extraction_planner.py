from __future__ import annotations

import pytest

from great_expectations.execution_engine.metric_execution_plan import ComparisonPredicate
from great_expectations.execution_engine.suite_extraction_planner import (
    plan_suite_projection,
)
from great_expectations.expectations.core import (
    ExpectColumnMeanToBeBetween,
    ExpectColumnValuesToNotBeNull,
    ExpectTableColumnsToMatchOrderedList,
    ExpectTableRowCountToEqual,
)
from great_expectations.expectations.row_conditions import Column

pytestmark = pytest.mark.unit


def test_projection_collects_suite_domain_condition_and_evidence_columns() -> None:
    configurations = (
        ExpectTableRowCountToEqual(value=2).configuration,
        ExpectColumnMeanToBeBetween(
            column="value",
            min_value=1,
            row_condition=Column("active") == True,  # noqa: E712
        ).configuration,
        ExpectColumnValuesToNotBeNull(
            column="name",
            result_format={
                "result_format": "COMPLETE",
                "unexpected_index_column_names": ["id"],
            },
        ).configuration,
    )

    plan = plan_suite_projection(configurations)

    assert plan.pushdown_safe
    assert plan.columns == ("value", "active", "name", "id")
    assert plan.fallback_reason is None
    assert plan.row_filter is None


def test_unknown_or_schema_sensitive_expectation_falls_back_to_all_columns() -> None:
    plan = plan_suite_projection(
        [ExpectTableColumnsToMatchOrderedList(column_list=["id", "value"]).configuration]
    )

    assert not plan.pushdown_safe
    assert plan.columns == ()
    assert plan.fallback_reason == (
        "unsupported expectation: expect_table_columns_to_match_ordered_list"
    )


def test_identical_structured_suite_conditions_become_one_safe_source_filter() -> None:
    condition = Column("active") == True  # noqa: E712
    plan = plan_suite_projection(
        [
            ExpectColumnMeanToBeBetween(
                column="value", min_value=1, row_condition=condition
            ).configuration,
            ExpectColumnValuesToNotBeNull(column="name", row_condition=condition).configuration,
        ]
    )

    assert plan.pushdown_safe
    assert plan.columns == ("value", "active", "name")
    assert isinstance(plan.row_filter, ComparisonPredicate)


def test_different_or_missing_conditions_are_not_pushed_to_source() -> None:
    plan = plan_suite_projection(
        [
            ExpectColumnMeanToBeBetween(
                column="value",
                min_value=1,
                row_condition=Column("active") == True,  # noqa: E712
            ).configuration,
            ExpectColumnValuesToNotBeNull(column="name").configuration,
        ]
    )

    assert plan.pushdown_safe
    assert plan.row_filter is None
