from __future__ import annotations

from great_expectations.compatibility.sqlalchemy import sqlalchemy as sa
from great_expectations.execution_engine import (
    DuckDBExecutionEngine,
    PandasExecutionEngine,
    SparkDFExecutionEngine,
    SqlAlchemyExecutionEngine,
)
from great_expectations.execution_engine.metric_execution_plan import (
    ColumnComparisonPredicate,
    ColumnReference,
    ComparisonOperator,
)
from great_expectations.expectations.metrics.map_metric_provider import (
    ColumnPairMapMetricProvider,
    column_pair_condition_partial,
)


class ColumnPairValuesEqual(ColumnPairMapMetricProvider):
    condition_metric_name = "column_pair_values.equal"
    condition_domain_keys = (
        "batch_id",
        "table",
        "column_A",
        "column_B",
        "row_condition",
        "condition_parser",
        "ignore_row_if",
    )
    condition_value_keys = ()

    # noinspection PyPep8Naming
    @column_pair_condition_partial(engine=PandasExecutionEngine)
    def _pandas(cls, column_A, column_B, **kwargs):
        return column_A == column_B

    # noinspection PyPep8Naming
    @column_pair_condition_partial(engine=SqlAlchemyExecutionEngine)
    def _sqlalchemy(cls, column_A, column_B, **kwargs):
        row_wise_cond = sa.and_(
            column_A == column_B,
            sa.not_(sa.or_(column_A == None, column_B == None)),  # noqa: E711 # FIXME CoP
        )
        return row_wise_cond

    # noinspection PyPep8Naming
    @column_pair_condition_partial(engine=SparkDFExecutionEngine)
    def _spark(cls, column_A, column_B, **kwargs):
        row_wise_cond = column_A.eqNullSafe(column_B)
        return row_wise_cond

    @column_pair_condition_partial(
        engine=DuckDBExecutionEngine,
        null_comparison_is_unexpected=True,
    )
    def _duckdb(cls, column_A, column_B, _column_A_name, _column_B_name, **kwargs):
        return ColumnComparisonPredicate(
            ColumnReference(_column_A_name),
            ComparisonOperator.EQUAL,
            ColumnReference(_column_B_name),
        )
