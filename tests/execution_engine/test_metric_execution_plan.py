from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from great_expectations.execution_engine import DuckDBExecutionEngine
from great_expectations.execution_engine.duckdb_metric_compiler import DuckDBMetricCompiler
from great_expectations.execution_engine.execution_engine import (
    MetricComputationConfiguration,
)
from great_expectations.execution_engine.metric_execution_plan import (
    AggregateFunction,
    AggregateMetricExpression,
    AndPredicate,
    AssertionSpec,
    BetweenPredicate,
    BooleanPredicate,
    ColumnComparisonPredicate,
    ColumnReference,
    ComparisonOperator,
    ComparisonPredicate,
    ConditionalCountMetricExpression,
    DataType,
    EvidenceRequest,
    InSetPredicate,
    LiteralValue,
    MetricExecutionPlan,
    MetricExpression,
    MetricReference,
    NotPredicate,
    NullPredicate,
    RatioValue,
    RegexPredicate,
    ResultDetailLevel,
    ScalarType,
    ScalarValue,
    ValidationPlan,
    ValueComparisonAssertion,
)
from great_expectations.execution_engine.snowflake_metric_compiler import (
    SnowflakeMetricCompiler,
)
from great_expectations.validator.metric_configuration import MetricConfiguration
from great_expectations.validator.validation_graph import ValidationGraph

pytestmark = pytest.mark.unit


def _computation(
    metric_name: str,
    expression: MetricExpression,
    domain_kwargs: dict,
    value_kwargs: dict | None = None,
) -> MetricComputationConfiguration:
    return MetricComputationConfiguration(
        metric_configuration=MetricConfiguration(
            metric_name=metric_name,
            metric_domain_kwargs=domain_kwargs,
            metric_value_kwargs=value_kwargs,
        ),
        metric_fn=expression,
        metric_provider_kwargs={},
        compute_domain_kwargs=domain_kwargs,
        accessor_domain_kwargs={},
    )


def test_plan_fuses_metrics_with_the_same_domain() -> None:
    domain = {"batch_id": "batch", "column": "value"}
    computations = [
        _computation(
            "column.min",
            AggregateMetricExpression(
                function=AggregateFunction.MIN,
                column=ColumnReference("value"),
            ),
            domain,
        ),
        _computation(
            "column.max",
            AggregateMetricExpression(
                function=AggregateFunction.MAX,
                column=ColumnReference("value"),
            ),
            domain,
        ),
    ]

    plan = MetricExecutionPlan.from_computations(computations)

    assert len(plan.queries) == 1
    assert plan.logical_metric_count == 2
    assert plan.physical_query_count == 1
    assert plan.scans_avoided == 1
    assert plan.diagnostics.logical_metric_count == 2
    assert plan.diagnostics.physical_query_count == 1
    assert plan.diagnostics.scans_avoided == 1
    assert [metric.alias for metric in plan.queries[0].metrics] == ["m0", "m1"]
    assert [metric.metric_id for metric in plan.queries[0].metrics] == [
        computation.metric_configuration.id for computation in computations
    ]


def test_validation_plan_preserves_logical_domains_and_result_requirements() -> None:
    computation = _computation(
        "column_values.between.unexpected_count",
        ConditionalCountMetricExpression(BooleanPredicate(True)),
        {"batch_id": "batch", "column": "value"},
        {
            "result_format": {
                "result_format": "COMPLETE",
                "partial_unexpected_count": 25,
                "unexpected_index_column_names": ["id"],
                "return_unexpected_index_query": True,
            }
        },
    )

    plan = ValidationPlan.from_computations([computation])

    assert len(plan.domains) == 1
    assert plan.metrics[0].result.detail is ResultDetailLevel.COMPLETE
    assert plan.metrics[0].result.partial_unexpected_count == 25
    assert plan.metrics[0].result.unexpected_index_columns == ("id",)
    assert plan.metrics[0].result.return_unexpected_index_query
    assert MetricExecutionPlan.from_validation_plan(plan).logical_metric_count == 1


def test_validation_plan_round_trips_typed_values_assertions_and_evidence() -> None:
    computation = _computation(
        "column_values.between.unexpected_count",
        ConditionalCountMetricExpression(
            ComparisonPredicate(
                ColumnReference("created_at", DataType(ScalarType.DATE)),
                ComparisonOperator.GREATER_THAN_OR_EQUAL,
                date(2026, 1, 1),
            )
        ),
        {"batch_id": "batch", "column": "created_at"},
        {"result_format": "COMPLETE"},
    )
    metric_id = computation.metric_configuration.id
    logical = ValidationPlan.from_computations([computation])
    plan = ValidationPlan(
        metrics=logical.metrics,
        assertions=(
            AssertionSpec(
                id="mostly-valid",
                expression=ValueComparisonAssertion(
                    left=RatioValue(
                        numerator=MetricReference(metric_id),
                        denominator=LiteralValue(10),
                    ),
                    operator=ComparisonOperator.LESS_THAN_OR_EQUAL,
                    right=LiteralValue(Decimal("0.10")),
                ),
            ),
        ),
    )

    restored = ValidationPlan.from_json(plan.to_json())

    assert restored == plan
    assert isinstance(restored.metrics[0].evidence, EvidenceRequest)
    assert restored.metrics[0].evidence.requires_unexpected_rows
    assert restored.evaluate_assertions({metric_id: 1}) == {"mostly-valid": True}
    assert "mostly-valid" in restored.explain()
    assert "COMPLETE" in restored.explain()


def test_typed_literals_compile_consistently_for_duckdb_and_snowflake() -> None:
    predicate = ComparisonPredicate(
        ColumnReference("created_at"),
        ComparisonOperator.GREATER_THAN_OR_EQUAL,
        ScalarValue.from_python(date(2026, 1, 1)),
    )

    expected = "\"created_at\" >= DATE '2026-01-01'"
    assert DuckDBMetricCompiler().compile_predicate(predicate) == expected
    assert SnowflakeMetricCompiler().compile_predicate(predicate) == expected


def test_plan_separates_different_domains() -> None:
    expression = AggregateMetricExpression(function=AggregateFunction.COUNT)
    plan = MetricExecutionPlan.from_computations(
        [
            _computation("table.row_count", expression, {"batch_id": "one"}),
            _computation("table.row_count", expression, {"batch_id": "two"}),
        ]
    )

    assert len(plan.queries) == 2


def test_duckdb_compiler_quotes_identifiers_and_distinct() -> None:
    expression = AggregateMetricExpression(
        function=AggregateFunction.COUNT,
        column=ColumnReference('odd"column'),
        distinct=True,
    )

    assert DuckDBMetricCompiler().compile(expression) == 'COUNT(DISTINCT "odd""column")'


def test_duckdb_compiler_compiles_nested_typed_predicates() -> None:
    column = ColumnReference('odd"column')
    predicate = AndPredicate(
        (
            NullPredicate(column, is_null=False),
            NotPredicate(
                AndPredicate(
                    (
                        ComparisonPredicate(
                            column,
                            ComparisonOperator.GREATER_THAN_OR_EQUAL,
                            2,
                        ),
                        InSetPredicate(column, (2, 3)),
                    )
                )
            ),
        )
    )

    assert DuckDBMetricCompiler().compile_predicate(predicate) == (
        '("odd""column" IS NOT NULL) AND (NOT (("odd""column" >= 2) AND ("odd""column" IN (2, 3))))'
    )


def test_compilers_handle_column_pairs_and_range_boundaries() -> None:
    predicate = AndPredicate(
        (
            ColumnComparisonPredicate(
                ColumnReference("actual"),
                ComparisonOperator.EQUAL,
                ColumnReference("expected"),
            ),
            BetweenPredicate(
                ColumnReference("score"),
                lower_bound=0,
                upper_bound=1,
                include_upper=False,
            ),
        )
    )
    expected = '("actual" = "expected") AND (("score" >= 0) AND ("score" < 1))'

    assert DuckDBMetricCompiler().compile_predicate(predicate) == expected
    assert SnowflakeMetricCompiler().compile_predicate(predicate) == expected


def test_snowflake_compiler_uses_snowflake_regex_and_shared_aggregates() -> None:
    compiler = SnowflakeMetricCompiler()

    assert (
        compiler.compile(
            AggregateMetricExpression(
                AggregateFunction.MEDIAN,
                ColumnReference('odd"column'),
            )
        )
        == 'MEDIAN("odd""column")'
    )
    assert (
        compiler.compile(
            ConditionalCountMetricExpression(RegexPredicate(ColumnReference("value"), "^a"))
        )
        == "COUNT_IF(REGEXP_LIKE(\"value\", '^a'))"
    )


def test_duckdb_compiler_escapes_regex_literals() -> None:
    predicate = RegexPredicate(ColumnReference('odd"column'), "^O'Reilly$")

    assert DuckDBMetricCompiler().compile_predicate(predicate) == (
        "regexp_matches(\"odd\"\"column\", '^O''Reilly$')"
    )


def test_duckdb_engine_executes_typed_metrics_as_one_query(monkeypatch) -> None:
    class FakeAggregateResult:
        def fetchone(self):
            return (5, 2.5)

    class FakeRelation:
        def __init__(self) -> None:
            self.aggregate_calls: list[str] = []

        def aggregate(self, sql: str) -> FakeAggregateResult:
            self.aggregate_calls.append(sql)
            return FakeAggregateResult()

    relation = FakeRelation()
    engine = DuckDBExecutionEngine()
    monkeypatch.setattr(engine, "get_domain_records", lambda domain_kwargs: relation)
    domain = {"batch_id": "batch", "column": "value"}
    computations = [
        _computation(
            "table.row_count",
            AggregateMetricExpression(function=AggregateFunction.COUNT),
            domain,
        ),
        _computation(
            "column.mean",
            AggregateMetricExpression(
                function=AggregateFunction.MEAN,
                column=ColumnReference("value"),
            ),
            domain,
        ),
    ]

    result = engine.resolve_metric_bundle(computations)

    assert relation.aggregate_calls == ['(COUNT(*)) AS m0, (AVG("value")) AS m1']
    assert result == {
        computations[0].metric_configuration.id: 5,
        computations[1].metric_configuration.id: 2.5,
    }
    diagnostics = engine.last_metric_plan_diagnostics
    assert diagnostics is not None
    assert diagnostics.logical_metric_count == 2
    assert diagnostics.physical_query_count == 1
    assert diagnostics.scans_avoided == 1


def test_validation_graph_fuses_typed_duckdb_aggregates(monkeypatch) -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data("batch", pd.DataFrame({"value": [1, 2, 3, 4, 10]}))
    domain = {"batch_id": "batch", "column": "value"}
    configurations = [
        MetricConfiguration(metric_name=name, metric_domain_kwargs=domain)
        for name in ("column.min", "column.max", "column.mean", "column.sum")
    ]
    plans: list[MetricExecutionPlan] = []
    original_resolve = engine._resolve_metric_execution_plan

    def record_plan(plan: MetricExecutionPlan):
        plans.append(plan)
        return original_resolve(plan)

    monkeypatch.setattr(engine, "_resolve_metric_execution_plan", record_plan)
    graph = ValidationGraph(execution_engine=engine)
    for configuration in configurations:
        graph.build_metric_dependency_graph(configuration)

    resolved, aborted = graph.resolve(show_progress_bars=False)

    assert not aborted
    assert resolved[configurations[0].id] == 1
    assert resolved[configurations[1].id] == 10
    assert resolved[configurations[2].id] == 4.0
    assert resolved[configurations[3].id] == 20
    assert any(len(query.metrics) == 4 for plan in plans for query in plan.queries)


def test_additional_typed_aggregates_preserve_results() -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data("batch", pd.DataFrame({"value": [1, 2, 3, 4, 10]}))
    domain = {"batch_id": "batch", "column": "value"}

    def resolve(metric_name: str):
        configuration = MetricConfiguration(metric_name=metric_name, metric_domain_kwargs=domain)
        graph = ValidationGraph(execution_engine=engine)
        graph.build_metric_dependency_graph(configuration)
        resolved, aborted = graph.resolve(show_progress_bars=False)
        assert not aborted
        return resolved[configuration.id]

    assert resolve("column.distinct_values.count") == 5
    assert math.isclose(resolve("column.standard_deviation"), math.sqrt(12.5))
    assert resolve("column.median") == 3


@pytest.mark.parametrize(
    ("metric_name", "value_kwargs", "expected"),
    [
        ("column_values.null.unexpected_count", {}, 4),
        ("column_values.nonnull.unexpected_count", {}, 1),
        ("column_values.between.unexpected_count", {"min_value": 2, "max_value": 3}, 2),
        ("column_values.in_set.unexpected_count", {"value_set": [1, 3]}, 2),
        ("column_values.not_in_set.unexpected_count", {"value_set": [1, 3]}, 2),
    ],
)
def test_typed_map_predicates_preserve_unexpected_counts(
    metric_name: str,
    value_kwargs: dict,
    expected: int,
) -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data("batch", pd.DataFrame({"value": [1, 2, 3, None, 10]}))
    configuration = MetricConfiguration(
        metric_name=metric_name,
        metric_domain_kwargs={"batch_id": "batch", "column": "value"},
        metric_value_kwargs=value_kwargs,
    )
    graph = ValidationGraph(execution_engine=engine)
    graph.build_metric_dependency_graph(configuration)

    resolved, aborted = graph.resolve(show_progress_bars=False)

    assert not aborted
    assert resolved[configuration.id] == expected


def test_conditional_count_is_a_typed_metric_expression() -> None:
    expression = ConditionalCountMetricExpression(BooleanPredicate(True))

    assert DuckDBMetricCompiler().compile(expression) == "COUNT_IF(TRUE)"


@pytest.mark.parametrize(
    ("metric_name", "expected"),
    [
        ("column_values.match_regex.unexpected_count", 1),
        ("column_values.not_match_regex.unexpected_count", 2),
    ],
)
def test_typed_regex_predicates_preserve_unexpected_counts(
    metric_name: str,
    expected: int,
) -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data("batch", pd.DataFrame({"value": ["abc", "123", "also", None]}))
    configuration = MetricConfiguration(
        metric_name=metric_name,
        metric_domain_kwargs={"batch_id": "batch", "column": "value"},
        metric_value_kwargs={"regex": "^a"},
    )
    graph = ValidationGraph(execution_engine=engine)
    graph.build_metric_dependency_graph(configuration)

    resolved, aborted = graph.resolve(show_progress_bars=False)

    assert not aborted
    assert resolved[configuration.id] == expected


def test_typed_predicate_drives_unexpected_values_indices_and_query() -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data(
        "batch",
        pd.DataFrame(
            {
                "id": ["a", "b", "c", "d", "e"],
                "value": [1, 2, 3, None, 10],
            }
        ),
    )
    domain = {"batch_id": "batch", "column": "value"}
    result_format = {
        "result_format": "COMPLETE",
        "partial_unexpected_count": 20,
        "unexpected_index_column_names": ["id"],
        "return_unexpected_index_query": True,
    }
    value_kwargs = {
        "min_value": 2,
        "max_value": 3,
        "result_format": result_format,
    }
    configurations = [
        MetricConfiguration(
            metric_name=f"column_values.between.{suffix}",
            metric_domain_kwargs=domain,
            metric_value_kwargs=value_kwargs,
        )
        for suffix in ("unexpected_values", "unexpected_index_list", "unexpected_index_query")
    ]
    graph = ValidationGraph(execution_engine=engine)
    for configuration in configurations:
        graph.build_metric_dependency_graph(configuration)

    resolved, aborted = graph.resolve(show_progress_bars=False)

    assert not aborted
    assert resolved[configurations[0].id] == [1.0, 10.0]
    assert resolved[configurations[1].id] == [
        {"id": "a", "value": 1.0},
        {"id": "e", "value": 10.0},
    ]
    query = resolved[configurations[2].id]
    assert '"value" IS NOT NULL' in query
    assert '"value" >= 2' in query
    assert '"value" <= 3' in query


def test_validation_graph_fuses_multiple_unexpected_counts(monkeypatch) -> None:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data("batch", pd.DataFrame({"value": [1, 2, 3, None, 10]}))
    domain = {"batch_id": "batch", "column": "value"}
    configurations = [
        MetricConfiguration(
            metric_name="column_values.between.unexpected_count",
            metric_domain_kwargs=domain,
            metric_value_kwargs={"min_value": 2, "max_value": 3},
        ),
        MetricConfiguration(
            metric_name="column_values.in_set.unexpected_count",
            metric_domain_kwargs=domain,
            metric_value_kwargs={"value_set": [1, 3]},
        ),
    ]
    plans: list[MetricExecutionPlan] = []
    original_resolve = engine._resolve_metric_execution_plan

    def record_plan(plan: MetricExecutionPlan):
        plans.append(plan)
        return original_resolve(plan)

    monkeypatch.setattr(engine, "_resolve_metric_execution_plan", record_plan)
    graph = ValidationGraph(execution_engine=engine)
    for configuration in configurations:
        graph.build_metric_dependency_graph(configuration)

    resolved, aborted = graph.resolve(show_progress_bars=False)

    assert not aborted
    assert resolved[configurations[0].id] == 2
    assert resolved[configurations[1].id] == 2
    assert any(
        len(query.metrics) == 2
        and all(
            isinstance(metric.expression, ConditionalCountMetricExpression)
            for metric in query.metrics
        )
        for plan in plans
        for query in plan.queries
    )
