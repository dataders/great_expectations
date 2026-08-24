from __future__ import annotations

import os

import pytest

import great_expectations as gx
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.core import ExpectationSuite
from great_expectations.datasource.fluent.snowflake_adbc_datasource import (
    SnowflakeADBCDatasource,
)
from great_expectations.execution_engine.arrow_batch_source import ArrowQueryStream
from great_expectations.execution_engine.arrow_replay import ArrowReplayLimitExceeded
from great_expectations.execution_engine.metric_execution_plan import (
    AggregateFunction,
    AggregateMetricExpression,
    BetweenPredicate,
    ColumnComparisonPredicate,
    ColumnReference,
    ComparisonOperator,
    ConditionalCountMetricExpression,
)
from great_expectations.execution_engine.snowflake_metric_compiler import (
    SnowflakeMetricCompiler,
)
from great_expectations.expectations.core import (
    ExpectColumnMeanToBeBetween,
    ExpectColumnValuesToNotBeNull,
)
from great_expectations.expectations.row_conditions import Column


class _Resource:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _ArrowSource:
    def __init__(self) -> None:
        self.query_count = 0
        self.resources: list[tuple[_Resource, _Resource]] = []

    def execute(self, sql, parameters=None, *, query_tag=None) -> ArrowQueryStream:
        self.query_count += 1
        table = pa.table(
            {
                "id": [1, 2, 3],
                "value": [10, 20, 30],
                "nullable": [None, 1, None],
            }
        )
        cursor = _Resource()
        connection = _Resource()
        self.resources.append((cursor, connection))
        return ArrowQueryStream(
            reader=pa.RecordBatchReader.from_batches(table.schema, table.to_batches()),
            cursor=cursor,
            connection=connection,
        )

    def test_connection(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.mark.integration
@pytest.mark.duckdb
def test_adbc_arrow_stream_is_validated_by_duckdb(mocker, tmp_path) -> None:
    source = _ArrowSource()
    mocker.patch.object(SnowflakeADBCDatasource, "get_arrow_source", return_value=source)
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_snowflake_adbc(
        name="snowflake_adbc",
        account="org-account",
        user="gx_user",
        database="analytics",
        schema="quality",
        warehouse="compute_wh",
        role="quality_role",
        private_key_path="/keys/rsa_key.p8",
        arrow_replay_strategy="ipc",
        arrow_replay_directory=str(tmp_path),
    )
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")
    validator = context.get_validator(batch_request=asset.build_batch_request())

    row_count = validator.expect_table_row_count_to_equal(3)
    mean = validator.expect_column_mean_to_be_between(column="value", min_value=20, max_value=20)
    nonnull = validator.expect_column_values_to_not_be_null(column="nullable")
    pair_equal = validator.expect_column_pair_values_to_be_equal(column_A="id", column_B="value")
    pair_greater = validator.expect_column_pair_values_a_to_be_greater_than_b(
        column_A="value", column_B="id"
    )

    assert row_count.success
    assert mean.success
    assert mean.result["observed_value"] == 20.0
    assert not nonnull.success
    assert nonnull.result["unexpected_count"] == 2
    assert not pair_equal.success
    assert pair_equal.result["unexpected_count"] == 3
    assert pair_greater.success
    assert source.query_count == 2  # asset connection probe plus one validation extraction


@pytest.mark.integration
@pytest.mark.duckdb
def test_adbc_replay_limit_aborts_without_leaking_ipc_artifact(mocker, tmp_path) -> None:
    source = _ArrowSource()
    mocker.patch.object(SnowflakeADBCDatasource, "get_arrow_source", return_value=source)
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_snowflake_adbc(
        name="snowflake_adbc_limited",
        account="org-account",
        user="gx_user",
        database="analytics",
        schema="quality",
        warehouse="compute_wh",
        role="quality_role",
        private_key_path="/keys/rsa_key.p8",
        arrow_replay_strategy="ipc",
        arrow_replay_directory=str(tmp_path),
        arrow_replay_max_arrow_bytes=1,
    )
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")

    with pytest.raises(ArrowReplayLimitExceeded, match="max_arrow_bytes"):
        asset.get_batch(asset.build_batch_request())

    assert source.query_count == 2
    assert list(tmp_path.iterdir()) == []
    assert all(cursor.closed and connection.closed for cursor, connection in source.resources)


@pytest.mark.integration
@pytest.mark.snowflake
@pytest.mark.duckdb
def test_live_snowflake_adbc_stream_is_validated_by_duckdb(tmp_path) -> None:
    required = (
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "SNOWFLAKE_WAREHOUSE",
        "SNOWFLAKE_ROLE",
        "SNOWFLAKE_PRIVATE_KEY",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        pytest.skip(f"Missing Snowflake ADBC environment: {', '.join(missing)}")

    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_snowflake_adbc(
        name="snowflake_adbc_live",
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ["SNOWFLAKE_SCHEMA"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        role=os.environ["SNOWFLAKE_ROLE"],
        private_key=os.environ["SNOWFLAKE_PRIVATE_KEY"],
        arrow_replay_strategy="ipc",
        arrow_replay_directory=str(tmp_path),
    )
    try:
        asset = datasource.add_query_asset(
            name="arrow_values",
            query=(
                "SELECT column1 AS id, column2 AS value, column3 AS active "
                "FROM VALUES (1, 10, TRUE), (2, 20, FALSE), (3, 30, TRUE)"
            ),
        )
        condition = Column("ACTIVE") == True  # noqa: E712
        suite = ExpectationSuite(
            name="live-pushdown-suite",
            expectations=[
                ExpectColumnMeanToBeBetween(
                    column="VALUE",
                    min_value=20,
                    max_value=20,
                    row_condition=condition,
                ),
                ExpectColumnValuesToNotBeNull(
                    column="ID",
                    row_condition=condition,
                ),
            ],
        )
        validator = context.get_validator(
            expectation_suite=suite,
            batch_request=asset.build_batch_request(),
        )

        validation = validator.validate()
        assert validation.success
        assert (
            datasource.get_execution_engine().batch_manager.active_batch_data.relation.fetchall()
            == [
                (10, True, 1),
                (30, True, 3),
            ]
        )

        compiler = SnowflakeMetricCompiler()
        expressions = (
            AggregateMetricExpression(AggregateFunction.COUNT),
            AggregateMetricExpression(AggregateFunction.MEAN, ColumnReference("VALUE")),
            AggregateMetricExpression(AggregateFunction.MEDIAN, ColumnReference("VALUE")),
            ConditionalCountMetricExpression(BetweenPredicate(ColumnReference("VALUE"), 15, 25)),
            ConditionalCountMetricExpression(
                ColumnComparisonPredicate(
                    ColumnReference("VALUE"),
                    ComparisonOperator.GREATER_THAN,
                    ColumnReference("ID"),
                )
            ),
        )
        projection = ", ".join(
            f"{compiler.compile(expression)} AS m{index}"
            for index, expression in enumerate(expressions)
        )
        with datasource.get_arrow_source().execute(
            "SELECT "
            f"{projection} "
            "FROM (SELECT column1 AS id, column2 AS value "
            "FROM VALUES (1, 10), (2, 20), (3, 30))",
            query_tag="gx_validation_plan_compiler",
        ) as stream:
            compiled_result = stream.reader.read_all().to_pylist()[0]

        assert list(compiled_result.values()) == [3, 20, 20, 1, 3]
    finally:
        datasource.close()
