from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

from great_expectations.execution_engine.metric_execution_plan import (
    AndPredicate,
    ColumnReference,
    ComparisonOperator,
    ComparisonPredicate,
    InSetPredicate,
    NullPredicate,
    OrPredicate,
    PredicateExpression,
)
from great_expectations.expectations.row_conditions import (
    AndCondition,
    ComparisonCondition,
    Condition,
    NullityCondition,
    Operator,
    OrCondition,
    PassThroughCondition,
    deserialize_row_condition,
)

if TYPE_CHECKING:
    from great_expectations.expectations.expectation_configuration import (
        ExpectationConfiguration,
    )


_PROJECTION_SAFE_EXPECTATIONS = frozenset(
    {
        "expect_table_row_count_to_equal",
        "expect_table_row_count_to_be_between",
        "expect_column_min_to_be_between",
        "expect_column_max_to_be_between",
        "expect_column_mean_to_be_between",
        "expect_column_median_to_be_between",
        "expect_column_sum_to_be_between",
        "expect_column_stdev_to_be_between",
        "expect_column_unique_value_count_to_be_between",
        "expect_column_values_to_be_null",
        "expect_column_values_to_not_be_null",
        "expect_column_values_to_be_between",
        "expect_column_values_to_be_in_set",
        "expect_column_values_to_not_be_in_set",
        "expect_column_values_to_match_regex",
        "expect_column_values_to_not_match_regex",
        "expect_column_pair_values_to_be_equal",
        "expect_column_pair_values_a_to_be_greater_than_b",
    }
)


@dataclass(frozen=True)
class SuiteProjectionPlan:
    """Conservative projection that preserves every configured validation result."""

    columns: tuple[str, ...] = ()
    row_filter: PredicateExpression | None = None
    pushdown_safe: bool = False
    fallback_reason: str | None = None


def _condition_columns(  # noqa: C901, PLR0911 # FIXME CoP
    value: object,
) -> tuple[str, ...] | None:
    try:
        condition = deserialize_row_condition(value)
    except (TypeError, ValueError):
        return None
    if condition is None:
        return ()
    if isinstance(condition, (str, PassThroughCondition)):
        return None
    if isinstance(condition, (ComparisonCondition, NullityCondition)):
        return (condition.column.name,)
    if isinstance(condition, (AndCondition, OrCondition)):
        columns: list[str] = []
        for item in condition.conditions:
            item_columns = _condition_columns(item)
            if item_columns is None:
                return None
            columns.extend(item_columns)
        return tuple(columns)
    if isinstance(condition, Condition):
        return None
    return ()


_COMPARISON_OPERATORS = {
    Operator.EQUAL: ComparisonOperator.EQUAL,
    Operator.NOT_EQUAL: ComparisonOperator.NOT_EQUAL,
    Operator.LESS_THAN: ComparisonOperator.LESS_THAN,
    Operator.LESS_THAN_OR_EQUAL: ComparisonOperator.LESS_THAN_OR_EQUAL,
    Operator.GREATER_THAN: ComparisonOperator.GREATER_THAN,
    Operator.GREATER_THAN_OR_EQUAL: ComparisonOperator.GREATER_THAN_OR_EQUAL,
}


def _condition_predicate(condition: Condition) -> PredicateExpression:
    if isinstance(condition, NullityCondition):
        return NullPredicate(ColumnReference(condition.column.name), is_null=condition.is_null)
    if isinstance(condition, ComparisonCondition):
        column = ColumnReference(condition.column.name)
        if condition.operator in (Operator.IN, Operator.NOT_IN):
            return InSetPredicate(
                column,
                tuple(condition.parameter),
                negated=condition.operator == Operator.NOT_IN,
            )
        return ComparisonPredicate(
            column,
            _COMPARISON_OPERATORS[condition.operator],
            condition.parameter,
        )
    if isinstance(condition, AndCondition):
        return AndPredicate(tuple(_condition_predicate(item) for item in condition.conditions))
    if isinstance(condition, OrCondition):
        return OrPredicate(tuple(_condition_predicate(item) for item in condition.conditions))
    raise TypeError(f"Unsupported row condition: {type(condition)!r}")  # noqa: TRY003 # FIXME CoP


def plan_suite_projection(  # noqa: C901, PLR0911, PLR0912 # FIXME CoP
    configurations: Iterable[ExpectationConfiguration],
) -> SuiteProjectionPlan:
    """Find the minimum known-safe column set for the initial typed expectation subset.

    Unknown Expectations deliberately fall back to ``SELECT *``. Expectation failure
    predicates are never returned as extraction filters because that would change
    denominators and unexpected-row diagnostics.
    """

    columns: list[str] = []
    row_conditions: list[Condition | None] = []
    configurations = tuple(configurations)
    if not configurations:
        return SuiteProjectionPlan(fallback_reason="suite has no expectations")

    for configuration in configurations:
        expectation_type = configuration.type
        if expectation_type not in _PROJECTION_SAFE_EXPECTATIONS:
            return SuiteProjectionPlan(
                fallback_reason=f"unsupported expectation: {expectation_type}"
            )
        kwargs = configuration.kwargs
        for key in ("column", "column_A", "column_B"):
            value = kwargs.get(key)
            if isinstance(value, str):
                columns.append(value)
            elif value is not None:
                return SuiteProjectionPlan(
                    fallback_reason=(f"unresolved {key} in expectation: {expectation_type}")
                )
        column_list = kwargs.get("column_list") or ()
        if not isinstance(column_list, (list, tuple)) or any(
            not isinstance(column, str) for column in column_list
        ):
            return SuiteProjectionPlan(
                fallback_reason=f"unresolved column_list in expectation: {expectation_type}"
            )
        columns.extend(column_list)

        result_format = kwargs.get("result_format")
        if isinstance(result_format, dict):
            index_columns = result_format.get("unexpected_index_column_names") or ()
            if not isinstance(index_columns, (list, tuple)) or any(
                not isinstance(column, str) for column in index_columns
            ):
                return SuiteProjectionPlan(
                    fallback_reason=(
                        f"unresolved unexpected index in expectation: {expectation_type}"
                    )
                )
            columns.extend(index_columns)

        row_condition = kwargs.get("row_condition")
        if row_condition is not None:
            condition_columns = _condition_columns(row_condition)
            if condition_columns is None:
                return SuiteProjectionPlan(
                    fallback_reason=(f"untyped row condition in expectation: {expectation_type}")
                )
            columns.extend(condition_columns)
            condition = deserialize_row_condition(row_condition)
            assert isinstance(condition, Condition)
            row_conditions.append(condition)
        else:
            row_conditions.append(None)

    row_filter = None
    if row_conditions and all(condition is not None for condition in row_conditions):
        serialized_conditions = [condition.dict() for condition in row_conditions if condition]
        if all(value == serialized_conditions[0] for value in serialized_conditions[1:]):
            condition = row_conditions[0]
            assert condition is not None
            try:
                row_filter = _condition_predicate(condition)
            except (KeyError, TypeError, ValueError):
                row_filter = None

    return SuiteProjectionPlan(
        columns=tuple(dict.fromkeys(columns)),
        row_filter=row_filter,
        pushdown_safe=True,
    )
