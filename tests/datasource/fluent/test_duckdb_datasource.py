from __future__ import annotations

import duckdb
import pandas as pd
import pytest

import great_expectations as gx
from great_expectations.compatibility.polars import polars as pl
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.datasource.fluent.duckdb_datasource import (
    CSVAsset,
    DataFrameAsset,
    DuckDBDatasource,
    ParquetAsset,
)
from great_expectations.exceptions.exceptions import BuildBatchRequestError
from great_expectations.execution_engine.duckdb_batch_data import DuckDBBatchData
from great_expectations.execution_engine.metric_execution_plan import (
    ColumnReference,
    ComparisonOperator,
    ComparisonPredicate,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,x\n2,y\n3,\n4,z\n10,w\n")
    return str(path)


@pytest.fixture
def duckdb_datasource() -> DuckDBDatasource:
    context = gx.get_context(mode="ephemeral")
    return context.data_sources.add_duckdb(name="duckdb_ds")


def test_add_duckdb_datasource_registers_factory(duckdb_datasource: DuckDBDatasource):
    assert duckdb_datasource.type == "duckdb"
    assert duckdb_datasource.execution_engine_type.__name__ == "DuckDBExecutionEngine"


def test_add_csv_asset(duckdb_datasource: DuckDBDatasource, csv_path: str):
    asset = duckdb_datasource.add_csv_asset(name="my_csv", path=csv_path)
    assert isinstance(asset, CSVAsset)
    assert asset.path == csv_path
    assert duckdb_datasource.get_asset("my_csv") is asset


def test_get_batch_reads_csv_directly(duckdb_datasource: DuckDBDatasource, csv_path: str):
    asset = duckdb_datasource.add_csv_asset(name="my_csv", path=csv_path)
    batch_request = asset.build_batch_request()
    batch = duckdb_datasource.get_batch(batch_request)

    assert isinstance(batch.data, DuckDBBatchData)
    assert batch.data.relation.fetchall() == [
        (1, "x"),
        (2, "y"),
        (3, None),
        (4, "z"),
        (10, "w"),
    ]


def test_add_parquet_asset(duckdb_datasource: DuckDBDatasource):
    asset = duckdb_datasource.add_parquet_asset(
        name="my_parquet", path="/tmp/does_not_exist.parquet"
    )
    assert isinstance(asset, ParquetAsset)
    assert asset.type == "parquet"


def test_build_batch_request_rejects_options(duckdb_datasource: DuckDBDatasource, csv_path: str):
    asset = duckdb_datasource.add_csv_asset(name="my_csv", path=csv_path)
    with pytest.raises(BuildBatchRequestError):
        asset.build_batch_request(options={"unsupported": "value"})


def test_csv_projection_and_filter_are_applied_before_materialization(
    duckdb_datasource: DuckDBDatasource, csv_path: str
) -> None:
    asset = duckdb_datasource.add_csv_asset(name="projected", path=csv_path)
    request = asset.build_batch_request(
        options={
            "columns": ["a"],
            "row_filter": ComparisonPredicate(
                ColumnReference("a"), ComparisonOperator.GREATER_THAN, 2
            ),
        }
    )

    batch = asset.get_batch(request)

    assert batch.batch_spec["projection"] == ("a",)
    assert batch.data.relation.columns == ["a"]
    assert batch.data.relation.fetchall() == [(3,), (4,), (10,)]


def test_parquet_projection_and_filter_are_applied_before_materialization(
    duckdb_datasource: DuckDBDatasource, tmp_path
) -> None:
    path = tmp_path / "data.parquet"
    connection = duckdb.connect(":memory:")
    try:
        connection.from_arrow(pa.table({"a": [1, 2, 3], "unused": ["x", "y", "z"]})).write_parquet(
            str(path)
        )
    finally:
        connection.close()
    asset = duckdb_datasource.add_parquet_asset(name="projected", path=str(path))
    request = asset.build_batch_request(
        options={
            "columns": ["a"],
            "row_filter": ComparisonPredicate(
                ColumnReference("a"), ComparisonOperator.GREATER_THAN, 1
            ),
        }
    )

    batch = asset.get_batch(request)

    assert batch.data.relation.columns == ["a"]
    assert batch.data.relation.fetchall() == [(2,), (3,)]


class TestExpectationsAgainstDuckDBCSV:
    def test_row_count_and_mean_expectations_pass(
        self, duckdb_datasource: DuckDBDatasource, csv_path: str
    ):
        asset = duckdb_datasource.add_csv_asset(name="my_csv", path=csv_path)
        context = duckdb_datasource.data_context
        assert context is not None
        validator = context.get_validator(batch_request=asset.build_batch_request())

        row_count_result = validator.expect_table_row_count_to_equal(5)
        assert row_count_result.success

        mean_result = validator.expect_column_mean_to_be_between(
            column="a", min_value=3, max_value=5
        )
        assert mean_result.success
        assert mean_result.result["observed_value"] == 4.0

        min_result = validator.expect_column_min_to_be_between(column="a", min_value=0, max_value=1)
        assert min_result.success

        max_result = validator.expect_column_max_to_be_between(
            column="a", min_value=10, max_value=10
        )
        assert max_result.success


@pytest.fixture
def category_csv_path(tmp_path):
    path = tmp_path / "category.csv"
    path.write_text("a,b\n1,cat\n2,dog\n3,bird\n4,zzz\n10,cat\n")
    return str(path)


class TestMapExpectationsAgainstDuckDBCSV:
    """Covers the "does every row satisfy X" map-metric path, distinct from the
    table/column aggregate metrics covered above."""

    def _validator(self, duckdb_datasource: DuckDBDatasource, path: str):
        asset = duckdb_datasource.add_csv_asset(name="my_csv", path=path)
        context = duckdb_datasource.data_context
        assert context is not None
        return context.get_validator(batch_request=asset.build_batch_request())

    def test_not_be_null_and_be_null(self, duckdb_datasource: DuckDBDatasource, csv_path: str):
        validator = self._validator(duckdb_datasource, csv_path)

        not_null_result = validator.expect_column_values_to_not_be_null(column="b")
        assert not not_null_result.success
        assert not_null_result.result["unexpected_count"] == 1
        assert not_null_result.result["partial_unexpected_list"] == [None]

        all_present_result = validator.expect_column_values_to_not_be_null(column="a")
        assert all_present_result.success

        be_null_result = validator.expect_column_values_to_be_null(column="b", mostly=0.1)
        assert be_null_result.success
        assert be_null_result.result["unexpected_count"] == 4

    def test_in_set_and_not_in_set(
        self, duckdb_datasource: DuckDBDatasource, category_csv_path: str
    ):
        validator = self._validator(duckdb_datasource, category_csv_path)

        in_set_result = validator.expect_column_values_to_be_in_set(
            column="b", value_set=["cat", "dog", "bird"]
        )
        assert not in_set_result.success
        assert in_set_result.result["partial_unexpected_list"] == ["zzz"]

        not_in_set_result = validator.expect_column_values_to_not_be_in_set(
            column="b", value_set=["zzz"]
        )
        assert not not_in_set_result.success
        assert not_in_set_result.result["partial_unexpected_list"] == ["zzz"]

    def test_match_regex(self, duckdb_datasource: DuckDBDatasource, category_csv_path: str):
        validator = self._validator(duckdb_datasource, category_csv_path)

        result = validator.expect_column_values_to_match_regex(column="b", regex="^[a-z]+$")
        assert result.success

        result_fail = validator.expect_column_values_to_match_regex(column="b", regex="^cat$")
        assert not result_fail.success
        assert result_fail.result["unexpected_count"] == 3

    def test_between(self, duckdb_datasource: DuckDBDatasource, category_csv_path: str):
        validator = self._validator(duckdb_datasource, category_csv_path)

        result = validator.expect_column_values_to_be_between(column="a", min_value=1, max_value=5)
        assert not result.success
        assert result.result["partial_unexpected_list"] == [10]


@pytest.fixture
def sample_data() -> dict:
    return {"a": [1, 2, 3, 4, 10], "b": ["x", "y", None, "z", "w"]}


EXPECTED_ROWS = [(1, "x"), (2, "y"), (3, None), (4, "z"), (10, "w")]


def _make_polars_dataframe(data: dict):
    if not pl:
        pytest.skip("polars is not installed")
    return pl.DataFrame(data)


def _make_arrow_reader(data: dict):
    table = pa.table(data)
    return pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=2))


class TestDataFrameAsset:
    def test_add_dataframe_asset(self, duckdb_datasource: DuckDBDatasource):
        asset = duckdb_datasource.add_dataframe_asset(name="my_df")
        assert isinstance(asset, DataFrameAsset)
        assert duckdb_datasource.get_asset("my_df") is asset

    def test_build_batch_request_requires_dataframe_key(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict
    ):
        asset = duckdb_datasource.add_dataframe_asset(name="my_df")
        with pytest.raises(BuildBatchRequestError):
            asset.build_batch_request(options={})
        with pytest.raises(BuildBatchRequestError):
            asset.build_batch_request(options={"dataframe": pd.DataFrame(sample_data), "x": 1})

    def test_build_batch_request_rejects_unsupported_value(
        self, duckdb_datasource: DuckDBDatasource
    ):
        asset = duckdb_datasource.add_dataframe_asset(name="my_df")
        with pytest.raises(BuildBatchRequestError):
            asset.build_batch_request(options={"dataframe": [1, 2, 3]})

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(pd.DataFrame, id="pandas"),
            pytest.param(pa.table, id="pyarrow"),
            pytest.param(pa.record_batch, id="pyarrow_record_batch"),
            pytest.param(_make_arrow_reader, id="pyarrow_record_batch_reader"),
            pytest.param(_make_polars_dataframe, id="polars"),
            pytest.param(
                lambda d: duckdb.connect(":memory:").from_arrow(pa.table(d)),
                id="duckdb_relation",
            ),
        ],
    )
    def test_get_batch_matches_pandas_baseline(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, make_data
    ):
        asset = duckdb_datasource.add_dataframe_asset(name="candidate")
        batch_request = asset.build_batch_request(options={"dataframe": make_data(sample_data)})
        batch = asset.get_batch(batch_request)

        assert isinstance(batch.data, DuckDBBatchData)
        assert batch.data.relation.fetchall() == EXPECTED_ROWS

    def test_arrow_ingest_never_touches_pandas(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, mocker
    ):
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        asset = duckdb_datasource.add_dataframe_asset(name="arrow")
        batch = asset.get_batch(
            asset.build_batch_request(options={"dataframe": pa.table(sample_data)})
        )

        from_df_spy.assert_not_called()
        assert batch.data.relation.fetchall() == EXPECTED_ROWS

    def test_arrow_record_batch_ingest_never_touches_pandas(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, mocker
    ):
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        asset = duckdb_datasource.add_dataframe_asset(name="arrow-record-batch")
        batch = asset.get_batch(
            asset.build_batch_request(options={"dataframe": pa.record_batch(sample_data)})
        )

        from_df_spy.assert_not_called()
        assert batch.data.relation.fetchall() == EXPECTED_ROWS

    def test_arrow_reader_ingest_is_replayable_without_pandas(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, mocker
    ):
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        asset = duckdb_datasource.add_dataframe_asset(name="arrow-reader")
        batch = asset.get_batch(
            asset.build_batch_request(options={"dataframe": _make_arrow_reader(sample_data)})
        )

        from_df_spy.assert_not_called()
        assert batch.data.relation.fetchall() == EXPECTED_ROWS
        assert batch.data.relation.fetchall() == EXPECTED_ROWS

    def test_polars_ingest_never_touches_pandas(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, mocker
    ):
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        asset = duckdb_datasource.add_dataframe_asset(name="polars")
        batch = asset.get_batch(
            asset.build_batch_request(options={"dataframe": _make_polars_dataframe(sample_data)})
        )

        from_df_spy.assert_not_called()
        assert batch.data.relation.fetchall() == EXPECTED_ROWS


class TestValidateDataFrameAssetExpectations:
    """Runs the same expectations as TestExpectationsAgainstDuckDBCSV /
    TestMapExpectationsAgainstDuckDBCSV, but against in-memory Arrow/polars/relation data
    instead of a CSV file, to confirm the zero-copy path produces identical results."""

    def _validator(self, duckdb_datasource: DuckDBDatasource, data, *, name: str):
        asset = duckdb_datasource.add_dataframe_asset(name=name)
        context = duckdb_datasource.data_context
        assert context is not None
        batch_request = asset.build_batch_request(options={"dataframe": data})
        return context.get_validator(batch_request=batch_request)

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(pa.table, id="pyarrow"),
            pytest.param(pa.record_batch, id="pyarrow_record_batch"),
            pytest.param(_make_arrow_reader, id="pyarrow_record_batch_reader"),
        ],
    )
    def test_empty_arrow_batch_preserves_schema_and_validates_row_count(
        self, duckdb_datasource: DuckDBDatasource, make_data
    ) -> None:
        empty_data = {"id": pa.array([], type=pa.int64())}
        validator = self._validator(
            duckdb_datasource,
            make_data(empty_data),
            name="empty-arrow",
        )

        result = validator.expect_table_row_count_to_equal(0)

        assert result.success

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(pa.table, id="pyarrow"),
            pytest.param(pa.record_batch, id="pyarrow_record_batch"),
            pytest.param(_make_polars_dataframe, id="polars"),
            pytest.param(
                lambda d: duckdb.connect(":memory:").from_arrow(pa.table(d)),
                id="duckdb_relation",
            ),
        ],
    )
    def test_row_count_and_mean_expectations_pass(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, make_data
    ):
        validator = self._validator(duckdb_datasource, make_data(sample_data), name="candidate")

        row_count_result = validator.expect_table_row_count_to_equal(5)
        assert row_count_result.success

        mean_result = validator.expect_column_mean_to_be_between(
            column="a", min_value=3, max_value=5
        )
        assert mean_result.success
        assert mean_result.result["observed_value"] == 4.0

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(pa.table, id="pyarrow"),
            pytest.param(_make_polars_dataframe, id="polars"),
        ],
    )
    def test_not_be_null_matches_pandas_baseline(
        self, duckdb_datasource: DuckDBDatasource, sample_data: dict, make_data
    ):
        baseline_validator = self._validator(
            duckdb_datasource, pd.DataFrame(sample_data), name="baseline"
        )
        baseline_result = baseline_validator.expect_column_values_to_not_be_null(column="b")

        candidate_validator = self._validator(
            duckdb_datasource, make_data(sample_data), name="candidate"
        )
        candidate_result = candidate_validator.expect_column_values_to_not_be_null(column="b")

        assert candidate_result.success == baseline_result.success
        assert candidate_result.result == baseline_result.result
