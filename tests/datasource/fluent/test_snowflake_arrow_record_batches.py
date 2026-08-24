from __future__ import annotations

from typing import Any

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("snowflake.connector")

from great_expectations.datasource.fluent.snowflake_datasource import SnowflakeDatasource

pytestmark = pytest.mark.unit

CONNECTION_STRING = "snowflake://my_user:password@my_account/db/schema?warehouse=wh&role=role"


@pytest.fixture
def datasource() -> SnowflakeDatasource:
    return SnowflakeDatasource(name="snowflake", connection_string=CONNECTION_STRING)


@pytest.fixture
def connector_mocks(mocker):
    cursor = mocker.MagicMock()
    raw_connection = mocker.MagicMock()
    raw_connection.cursor.return_value = cursor
    engine = mocker.MagicMock()
    engine.raw_connection.return_value = raw_connection
    mocker.patch.object(SnowflakeDatasource, "get_engine", return_value=engine)
    return cursor, raw_connection


def _chunked_table() -> Any:
    return pa.Table.from_arrays(
        [pa.chunked_array([pa.array([1, 2]), pa.array([3])])],
        names=["id"],
    )


def test_query_arrow_record_batches_returns_real_record_batches_without_copying_buffers(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    first_table = _chunked_table()
    second_table = pa.table({"id": [4, 5]})
    cursor.fetch_arrow_batches.return_value = iter([first_table, second_table])

    batches = list(datasource.query_arrow_record_batches("select id from source"))

    assert all(isinstance(batch, pa.RecordBatch) for batch in batches)
    assert [batch.to_pydict() for batch in batches] == [
        {"id": [1, 2]},
        {"id": [3]},
        {"id": [4, 5]},
    ]
    assert (
        batches[0].column(0).buffers()[1].address
        == first_table.column("id").chunk(0).buffers()[1].address
    )
    cursor.execute.assert_called_once_with("select id from source")
    cursor.fetch_arrow_batches.assert_called_once_with()
    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_defers_query_until_iteration(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([])

    batches = datasource.query_arrow_record_batches("select id from source")

    raw_connection.cursor.assert_not_called()
    cursor.execute.assert_not_called()

    assert list(batches) == []
    cursor.execute.assert_called_once_with("select id from source")


def test_query_arrow_record_batches_forwards_bindings_precision_and_rechunks(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, _ = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([pa.table({"id": [1, 2, 3]})])

    batches = list(
        datasource.query_arrow_record_batches(
            "select id from source where id > %s",
            (0,),
            max_chunksize=1,
            force_microsecond_precision=True,
        )
    )

    assert [batch.num_rows for batch in batches] == [1, 1, 1]
    assert [batch.column(0)[0].as_py() for batch in batches] == [1, 2, 3]
    cursor.execute.assert_called_once_with("select id from source where id > %s", (0,))
    cursor.fetch_arrow_batches.assert_called_once_with(force_microsecond_precision=True)


def test_query_arrow_record_batches_does_not_forward_false_precision_to_old_connectors(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, _ = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([])

    list(
        datasource.query_arrow_record_batches(
            "select id from source",
            force_microsecond_precision=False,
        )
    )

    cursor.fetch_arrow_batches.assert_called_once_with()


def test_query_arrow_record_batches_rejects_precision_with_old_connector(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks

    def legacy_fetch_arrow_batches():
        return iter([])

    cursor.fetch_arrow_batches = legacy_fetch_arrow_batches

    with pytest.raises(
        RuntimeError,
        match=r"force_microsecond_precision requires snowflake-connector-python 4\.3\.0 or later",
    ):
        list(
            datasource.query_arrow_record_batches(
                "select id from source",
                force_microsecond_precision=True,
            )
        )

    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_closes_resources_when_iterator_is_closed_early(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([pa.table({"id": [1, 2, 3]})])

    batches = datasource.query_arrow_record_batches("select id from source")
    assert next(batches).num_rows == 3
    batches.close()

    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_returns_no_batches_for_an_empty_result(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([])

    batches = list(datasource.query_arrow_record_batches("select id from empty_source"))

    assert batches == []
    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_closes_resources_when_execute_raises(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.execute.side_effect = RuntimeError("query failed")

    with pytest.raises(RuntimeError, match="query failed"):
        list(datasource.query_arrow_record_batches("invalid query"))

    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_closes_resources_when_fetch_stream_raises(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks

    def failing_batches():
        yield pa.table({"id": [1]})
        raise RuntimeError("fetch failed")

    cursor.fetch_arrow_batches.return_value = failing_batches()

    with pytest.raises(RuntimeError, match="fetch failed"):
        list(datasource.query_arrow_record_batches("select id from source"))

    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_preserves_fetch_error_when_cleanup_also_fails(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks

    def failing_batches():
        raise RuntimeError("fetch failed")
        yield

    cursor.fetch_arrow_batches.return_value = failing_batches()
    cursor.close.side_effect = RuntimeError("cursor close failed")
    raw_connection.close.side_effect = RuntimeError("connection close failed")

    with pytest.raises(RuntimeError, match="fetch failed"):
        list(datasource.query_arrow_record_batches("select id from source"))

    cursor.close.assert_called_once_with()
    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_closes_connection_when_cursor_creation_raises(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    _, raw_connection = connector_mocks
    raw_connection.cursor.side_effect = RuntimeError("cursor failed")

    with pytest.raises(RuntimeError, match="cursor failed"):
        list(datasource.query_arrow_record_batches("select 1"))

    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_closes_connection_when_cursor_close_raises(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([])
    cursor.close.side_effect = RuntimeError("cursor close failed")

    with pytest.raises(RuntimeError, match="cursor close failed"):
        list(datasource.query_arrow_record_batches("select 1"))

    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_preserves_cursor_close_error_when_connection_close_also_fails(
    datasource: SnowflakeDatasource, connector_mocks
) -> None:
    cursor, raw_connection = connector_mocks
    cursor.fetch_arrow_batches.return_value = iter([])
    cursor.close.side_effect = RuntimeError("cursor close failed")
    raw_connection.close.side_effect = RuntimeError("connection close failed")

    with pytest.raises(RuntimeError, match="cursor close failed"):
        list(datasource.query_arrow_record_batches("select 1"))

    raw_connection.close.assert_called_once_with()


def test_query_arrow_record_batches_rejects_non_positive_chunk_size(
    datasource: SnowflakeDatasource,
) -> None:
    with pytest.raises(ValueError, match="max_chunksize must be greater than zero"):
        datasource.query_arrow_record_batches("select 1", max_chunksize=0)
