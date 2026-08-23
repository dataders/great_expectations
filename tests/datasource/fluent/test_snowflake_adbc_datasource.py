from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from great_expectations.compatibility import pydantic
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.core import ExpectationSuite
from great_expectations.datasource.fluent.snowflake_adbc_datasource import (
    SnowflakeADBCDatasource,
    SnowflakeADBCQueryAsset,
    SnowflakeADBCTableAsset,
)
from great_expectations.datasource.fluent.sources import DataSourceManager
from great_expectations.execution_engine.arrow_batch_source import ArrowQueryStream
from great_expectations.execution_engine.duckdb_batch_data import DuckDBBatchData
from great_expectations.execution_engine.metric_execution_plan import (
    ColumnReference,
    ComparisonOperator,
    ComparisonPredicate,
)
from great_expectations.expectations.core import (
    ExpectColumnMeanToBeBetween,
    ExpectColumnValuesToNotBeNull,
    ExpectTableRowCountToEqual,
)
from great_expectations.expectations.row_conditions import Column

if TYPE_CHECKING:
    from great_expectations.data_context import EphemeralDataContext

pytestmark = pytest.mark.unit


class _Cursor:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Connection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Source:
    def __init__(self) -> None:
        self.calls = []
        self.resources = []
        self.closed = False

    def execute(self, sql, parameters=None, *, query_tag=None) -> ArrowQueryStream:
        self.calls.append((sql, parameters, query_tag))
        table = pa.table({"id": [1, 2, 3], "value": [10, 20, 30], "nullable": [None, 1, None]})
        reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=2))
        cursor = _Cursor()
        connection = _Connection()
        self.resources.append((cursor, connection))
        return ArrowQueryStream(reader=reader, cursor=cursor, connection=connection)

    def test_connection(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _datasource(**kwargs) -> SnowflakeADBCDatasource:
    values = {
        "name": "snowflake_adbc",
        "account": "org-account",
        "user": "gx_user",
        "database": "analytics",
        "schema": "quality",
        "warehouse": "compute_wh",
        "role": "quality_role",
        "private_key_path": "/keys/rsa_key.p8",
    }
    values.update(kwargs)
    return SnowflakeADBCDatasource(**values)


def test_datasource_is_registered() -> None:
    assert DataSourceManager.type_lookup["snowflake_adbc"] is SnowflakeADBCDatasource


def test_external_browser_authentication_requires_no_secret() -> None:
    datasource = _datasource(
        auth_type="external_browser",
        private_key_path=None,
    )

    assert datasource.get_arrow_source().config.auth_type == "external_browser"


def test_key_pair_requires_exactly_one_key_source() -> None:
    with pytest.raises(pydantic.ValidationError, match="exactly one"):
        _datasource(private_key_path=None)
    with pytest.raises(pydantic.ValidationError, match="exactly one"):
        _datasource(private_key="also-a-key")


def test_replay_resource_limits_are_passed_to_duckdb() -> None:
    datasource = _datasource(
        arrow_replay_max_arrow_bytes=1024,
        arrow_replay_min_free_disk_bytes=2048,
    )

    engine = datasource.get_execution_engine()

    assert engine._arrow_replay_limits.max_arrow_bytes == 1024
    assert engine._arrow_replay_limits.minimum_free_disk_bytes == 2048


def test_table_asset_quotes_namespace() -> None:
    datasource = _datasource()
    datasource._arrow_source = _Source()
    asset = datasource.add_table_asset(
        name="events",
        table_name='odd"table',
        database="raw",
        schema_name="landing",
    )

    assert isinstance(asset, SnowflakeADBCTableAsset)
    assert asset._query() == 'SELECT * FROM "raw"."landing"."odd""table"'


def test_table_asset_pushes_projection_and_typed_filter_to_snowflake(
    ephemeral_context_with_defaults: EphemeralDataContext,
) -> None:
    datasource = _datasource(arrow_replay_strategy="memory")
    datasource._data_context = ephemeral_context_with_defaults
    source = _Source()
    datasource._arrow_source = source
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")
    request = asset.build_batch_request(
        options={
            "columns": ["id", "value"],
            "row_filter": ComparisonPredicate(
                ColumnReference("value"),
                ComparisonOperator.GREATER_THAN_OR_EQUAL,
                20,
            ),
        }
    )

    asset.get_batch(request)

    assert source.calls[-1] == (
        'SELECT "id", "value" FROM "analytics"."quality"."EVENTS" WHERE "value" >= 20',
        None,
        "gx_validation_snowflake_adbc_events",
    )


def test_context_plans_suite_projection_before_snowflake_extraction(
    ephemeral_context_with_defaults: EphemeralDataContext,
) -> None:
    datasource = _datasource(arrow_replay_strategy="memory")
    datasource._data_context = ephemeral_context_with_defaults
    source = _Source()
    datasource._arrow_source = source
    ephemeral_context_with_defaults._datasources[datasource.name] = datasource
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")
    suite = ExpectationSuite(
        name="projected-suite",
        expectations=[
            ExpectTableRowCountToEqual(value=3),
            ExpectColumnMeanToBeBetween(column="value", min_value=20, max_value=20),
        ],
    )

    ephemeral_context_with_defaults.get_validator(
        expectation_suite=suite,
        batch_request=asset.build_batch_request(),
    )

    assert source.calls[-1] == (
        'SELECT "value" FROM "analytics"."quality"."EVENTS"',
        None,
        "gx_validation_snowflake_adbc_events",
    )


def test_context_pushes_one_shared_suite_condition_to_snowflake(
    ephemeral_context_with_defaults: EphemeralDataContext,
) -> None:
    datasource = _datasource(arrow_replay_strategy="memory")
    datasource._data_context = ephemeral_context_with_defaults
    source = _Source()
    datasource._arrow_source = source
    ephemeral_context_with_defaults._datasources[datasource.name] = datasource
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")
    condition = Column("active") == True  # noqa: E712
    suite = ExpectationSuite(
        name="filtered-suite",
        expectations=[
            ExpectColumnMeanToBeBetween(column="value", min_value=20, row_condition=condition),
            ExpectColumnValuesToNotBeNull(column="nullable", row_condition=condition),
        ],
    )

    ephemeral_context_with_defaults.get_validator(
        expectation_suite=suite,
        batch_request=asset.build_batch_request(),
    )

    assert source.calls[-1] == (
        'SELECT "value", "active", "nullable" '
        'FROM "analytics"."quality"."EVENTS" WHERE "active" = TRUE',
        None,
        "gx_validation_snowflake_adbc_events",
    )


@pytest.mark.parametrize("strategy", ["memory", "ipc", "duckdb"])
def test_table_asset_streams_once_and_is_repeatable(
    strategy,
    tmp_path,
    ephemeral_context_with_defaults: EphemeralDataContext,
) -> None:
    datasource = _datasource(
        arrow_replay_strategy=strategy,
        arrow_replay_directory=str(tmp_path),
    )
    datasource._data_context = ephemeral_context_with_defaults
    source = _Source()
    datasource._arrow_source = source
    asset = datasource.add_table_asset(name="events", table_name="EVENTS")

    batch = asset.get_batch(asset.build_batch_request())

    assert isinstance(batch.data, DuckDBBatchData)
    assert batch.data.relation.aggregate("sum(value)").fetchone() == (60,)
    assert batch.data.relation.aggregate("sum(value)").fetchone() == (60,)
    assert source.calls == [
        (
            'SELECT * FROM "analytics"."quality"."EVENTS" LIMIT 1',
            None,
            "gx_test_asset_events",
        ),
        (
            'SELECT * FROM "analytics"."quality"."EVENTS"',
            None,
            "gx_validation_snowflake_adbc_events",
        ),
    ]
    assert all(cursor.closed and connection.closed for cursor, connection in source.resources)
    if strategy == "ipc":
        assert len(list(tmp_path.glob("gx-arrow-replay-*.arrow"))) == 1
        batch.data.close()
        assert list(tmp_path.glob("gx-arrow-replay-*.arrow")) == []


def test_query_asset_uses_same_arrow_path(
    ephemeral_context_with_defaults: EphemeralDataContext,
) -> None:
    datasource = _datasource(arrow_replay_strategy="memory")
    datasource._data_context = ephemeral_context_with_defaults
    source = _Source()
    datasource._arrow_source = source
    asset = datasource.add_query_asset(
        name="recent",
        query="WITH recent AS (SELECT 1) SELECT * FROM recent",
    )

    batch = datasource.get_batch(asset.build_batch_request())

    assert isinstance(asset, SnowflakeADBCQueryAsset)
    assert batch.data.relation.fetchall() == [
        (1, 10, None),
        (2, 20, 1),
        (3, 30, None),
    ]
    assert source.calls[0][0].startswith("SELECT * FROM (")
    assert source.calls[1][0] == asset.query


def test_close_releases_transport_and_execution_engine() -> None:
    datasource = _datasource()
    source = _Source()
    datasource._arrow_source = source
    datasource.get_execution_engine()

    datasource.close()

    assert source.closed
    assert datasource._arrow_source is None
    assert datasource.execution_engine is None
