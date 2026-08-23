from __future__ import annotations

import gc

import duckdb
import pandas as pd
import pytest

import great_expectations.exceptions as gx_exceptions
from great_expectations.compatibility.polars import polars as pl
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.core.batch_spec import RuntimeDataBatchSpec
from great_expectations.execution_engine import DuckDBExecutionEngine
from great_expectations.execution_engine.arrow_replay import ArrowReplayLimitExceeded
from great_expectations.execution_engine.duckdb_batch_data import (
    DuckDBBatchData,
    ReplayDiagnostics,
)
from great_expectations.expectations.row_conditions import Column
from great_expectations.validator.metric_configuration import MetricConfiguration
from great_expectations.validator.validation_graph import ValidationGraph

pytestmark = pytest.mark.unit


@pytest.fixture
def duckdb_engine() -> DuckDBExecutionEngine:
    engine = DuckDBExecutionEngine()
    engine.load_batch_data(
        "batch1",
        pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 10],
                "b": ["x", "y", None, "z", "w"],
            }
        ),
    )
    return engine


def _resolve(
    engine: DuckDBExecutionEngine, metric_name: str, domain_kwargs: dict, value_kwargs=None
):
    mc = MetricConfiguration(
        metric_name=metric_name,
        metric_domain_kwargs=domain_kwargs,
        metric_value_kwargs=value_kwargs,
    )
    graph = ValidationGraph(execution_engine=engine)
    graph.build_metric_dependency_graph(mc)
    resolved, aborted = graph.resolve(show_progress_bars=False)
    assert not aborted, f"metrics aborted: {aborted}"
    return resolved[mc.id]


class TestGetBatchDataAndMarkers:
    def test_load_dataframe_directly(self, duckdb_engine: DuckDBExecutionEngine):
        batch_data = duckdb_engine.batch_manager.active_batch_data
        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == [
            (1, "x"),
            (2, "y"),
            (3, None),
            (4, "z"),
            (10, "w"),
        ]

    def test_read_csv_path_batch_spec(self, duckdb_engine: DuckDBExecutionEngine, tmp_path):
        from great_expectations.core.batch_spec import PathBatchSpec

        csv_path = tmp_path / "data.csv"
        csv_path.write_text("a,b\n1,x\n2,y\n")

        batch_data, markers = duckdb_engine.get_batch_data_and_markers(
            PathBatchSpec(path=str(csv_path), reader_options={})
        )
        assert batch_data.relation.fetchall() == [(1, "x"), (2, "y")]
        assert markers["ge_load_time"] is not None


class TestConditionToFilterClause:
    def test_comparison_and_nullity(self, duckdb_engine: DuckDBExecutionEngine):
        condition = (Column("a") > 1) & Column("b").is_not_null()
        relation = duckdb_engine.get_domain_records(
            {"batch_id": "batch1", "row_condition": condition}
        )
        assert relation.fetchall() == [(2, "y"), (4, "z"), (10, "w")]

    def test_in_and_or(self, duckdb_engine: DuckDBExecutionEngine):
        condition = Column("a").is_in([1, 10]) | Column("b").is_null()
        relation = duckdb_engine.get_domain_records(
            {"batch_id": "batch1", "row_condition": condition}
        )
        assert relation.fetchall() == [(1, "x"), (3, None), (10, "w")]

    def test_not_in(self, duckdb_engine: DuckDBExecutionEngine):
        condition = Column("a").is_not_in([1, 2])
        relation = duckdb_engine.get_domain_records(
            {"batch_id": "batch1", "row_condition": condition}
        )
        assert relation.fetchall() == [(3, None), (4, "z"), (10, "w")]


class TestResolveMetricBundle:
    def test_table_row_count(self, duckdb_engine: DuckDBExecutionEngine):
        assert _resolve(duckdb_engine, "table.row_count", {"batch_id": "batch1"}) == 5

    def test_column_aggregates_bundle_in_one_query(self, duckdb_engine: DuckDBExecutionEngine):
        domain_kwargs = {"batch_id": "batch1", "column": "a"}
        assert _resolve(duckdb_engine, "column.mean", domain_kwargs) == 4.0
        assert _resolve(duckdb_engine, "column.min", domain_kwargs) == 1
        assert _resolve(duckdb_engine, "column.max", domain_kwargs) == 10

    def test_row_count_with_row_condition(self, duckdb_engine: DuckDBExecutionEngine):
        condition = Column("a") > 2
        domain_kwargs = {"batch_id": "batch1", "row_condition": condition}
        assert _resolve(duckdb_engine, "table.row_count", domain_kwargs) == 3


@pytest.fixture
def sample_dict() -> dict:
    return {"a": [1, 2, 3, 4, 10], "b": ["x", "y", None, "z", "w"]}


EXPECTED_ROWS = [(1, "x"), (2, "y"), (3, None), (4, "z"), (10, "w")]


def _make_polars_dataframe(data: dict):
    if not pl:
        pytest.skip("polars is not installed")
    return pl.DataFrame(data)


def _make_arrow_reader(data: dict):
    table = pa.table(data)
    return pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=2))


def _temporary_batch_tables(engine: DuckDBExecutionEngine) -> set[str]:
    return {
        name
        for (name,) in engine.connection.execute("SHOW TABLES").fetchall()
        if name.startswith("_gx_batch_")
    }


class TestZeroCopyIngest:
    """A batch created from an in-memory pyarrow.Table, pyarrow.RecordBatch,
    polars.DataFrame, or duckdb.DuckDBPyRelation should scan the caller's data directly
    through DuckDB's Arrow interop, never materializing a pandas DataFrame along the way."""

    def test_load_batch_data_from_pyarrow_table(self, sample_dict):
        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", pa.table(sample_dict))
        batch_data = engine.batch_manager.active_batch_data
        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_load_batch_data_from_pyarrow_record_batch(self, sample_dict):
        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", pa.record_batch(sample_dict))
        batch_data = engine.batch_manager.active_batch_data
        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_load_batch_data_from_record_batch_reader(self, sample_dict, tmp_path):
        engine = DuckDBExecutionEngine(arrow_replay_directory=tmp_path)
        engine.load_batch_data("batch1", _make_arrow_reader(sample_dict))
        batch_data = engine.batch_manager.active_batch_data

        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == EXPECTED_ROWS
        assert batch_data.relation.fetchall() == EXPECTED_ROWS
        assert len(list(tmp_path.glob("gx-arrow-replay-*.arrow"))) == 1

        engine.evict_batch_data("batch1")
        assert list(tmp_path.glob("gx-arrow-replay-*.arrow")) == []

    @pytest.mark.parametrize("strategy", ["memory", "ipc", "duckdb"])
    def test_reader_replay_exposes_lifecycle_diagnostics(self, sample_dict, tmp_path, strategy):
        engine = DuckDBExecutionEngine(
            arrow_replay_directory=tmp_path,
            arrow_replay_strategy=strategy,
        )
        batch_data, _ = engine.get_batch_data_and_markers(
            RuntimeDataBatchSpec(batch_data=_make_arrow_reader(sample_dict))
        )

        diagnostics = batch_data.replay_diagnostics
        assert diagnostics is not None
        assert diagnostics.strategy == strategy
        assert diagnostics.rows == 5
        assert diagnostics.record_batches == 3
        assert diagnostics.arrow_bytes is not None
        assert diagnostics.arrow_bytes > 0
        if strategy == "ipc":
            assert diagnostics.storage_bytes is not None
            assert diagnostics.storage_bytes > 0
            assert diagnostics.artifact_path is not None

        batch_data.close()
        assert diagnostics.closed
        assert diagnostics.cleanup_succeeded

    @pytest.mark.parametrize("strategy", ["memory", "ipc", "duckdb"])
    def test_reader_replay_byte_limit_aborts_without_leaking_resources(
        self, sample_dict, tmp_path, strategy
    ):
        engine = DuckDBExecutionEngine(
            arrow_replay_directory=tmp_path,
            arrow_replay_strategy=strategy,
            arrow_replay_max_arrow_bytes=1,
        )

        with pytest.raises(ArrowReplayLimitExceeded, match="max_arrow_bytes"):
            engine.get_batch_data_and_markers(
                RuntimeDataBatchSpec(batch_data=_make_arrow_reader(sample_dict))
            )

        assert list(tmp_path.glob("gx-arrow-replay-*.arrow")) == []
        assert _temporary_batch_tables(engine) == set()

    def test_replay_diagnostics_report_cleanup_failure(self, sample_dict):
        class FailingResource:
            def close(self) -> None:
                raise RuntimeError("cleanup failed")

        engine = DuckDBExecutionEngine()
        diagnostics = ReplayDiagnostics(strategy="test")
        batch_data = DuckDBBatchData(
            engine,
            engine.connection.from_arrow(pa.table(sample_dict)),
            owned_resources=(FailingResource(),),
            replay_diagnostics=diagnostics,
        )

        batch_data.close()

        assert diagnostics.closed
        assert diagnostics.cleanup_succeeded is False

    def test_path_batch_temporary_table_is_owned_by_batch(self, tmp_path):
        from great_expectations.core.batch_spec import PathBatchSpec

        csv_path = tmp_path / "owned.csv"
        csv_path.write_text("a\n1\n2\n")
        engine = DuckDBExecutionEngine()
        batch_data, _ = engine.get_batch_data_and_markers(
            PathBatchSpec(path=str(csv_path), reader_options={})
        )

        assert len(_temporary_batch_tables(engine)) == 1
        batch_data.close()
        assert _temporary_batch_tables(engine) == set()

    def test_abandoned_path_batch_finalizer_drops_temporary_table(self, tmp_path):
        from great_expectations.core.batch_spec import PathBatchSpec

        csv_path = tmp_path / "abandoned.csv"
        csv_path.write_text("a\n1\n2\n")
        engine = DuckDBExecutionEngine()
        batch_data, _ = engine.get_batch_data_and_markers(
            PathBatchSpec(path=str(csv_path), reader_options={})
        )

        assert len(_temporary_batch_tables(engine)) == 1
        del batch_data
        gc.collect()
        assert _temporary_batch_tables(engine) == set()

    def test_replacing_and_evicting_batch_drops_owned_temporary_table(self, tmp_path):
        from great_expectations.core.batch_spec import PathBatchSpec

        csv_path = tmp_path / "replace.csv"
        csv_path.write_text("a\n1\n2\n")
        engine = DuckDBExecutionEngine()
        first, _ = engine.get_batch_data_and_markers(
            PathBatchSpec(path=str(csv_path), reader_options={})
        )
        engine.load_batch_data("batch", first)
        second, _ = engine.get_batch_data_and_markers(
            PathBatchSpec(path=str(csv_path), reader_options={})
        )

        assert len(_temporary_batch_tables(engine)) == 2
        engine.load_batch_data("batch", second)
        assert len(_temporary_batch_tables(engine)) == 1

        engine.evict_batch_data("batch")
        assert _temporary_batch_tables(engine) == set()
        assert engine.batch_manager.active_batch_data is None

    def test_engine_close_removes_reader_replay_artifact(self, sample_dict, tmp_path):
        engine = DuckDBExecutionEngine(arrow_replay_directory=tmp_path)
        batch_data, _ = engine.get_batch_data_and_markers(
            RuntimeDataBatchSpec(batch_data=_make_arrow_reader(sample_dict))
        )

        assert batch_data.relation.fetchall() == EXPECTED_ROWS
        assert len(list(tmp_path.glob("gx-arrow-replay-*.arrow"))) == 1
        engine.close()
        assert list(tmp_path.glob("gx-arrow-replay-*.arrow")) == []

    def test_load_batch_data_from_polars_dataframe(self, sample_dict):
        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", _make_polars_dataframe(sample_dict))
        batch_data = engine.batch_manager.active_batch_data
        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_load_batch_data_from_duckdb_relation(self, sample_dict):
        # Simulates a caller who already holds a DuckDB relation (e.g. from a prior
        # query) rather than a dataframe.
        source_relation = duckdb.connect(":memory:").from_arrow(pa.table(sample_dict))
        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", source_relation)
        batch_data = engine.batch_manager.active_batch_data
        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_get_batch_data_and_markers_from_pyarrow_table(self, sample_dict):
        engine = DuckDBExecutionEngine()
        batch_data, markers = engine.get_batch_data_and_markers(
            RuntimeDataBatchSpec(batch_data=pa.table(sample_dict))
        )
        assert batch_data.relation.fetchall() == EXPECTED_ROWS
        assert markers["ge_load_time"] is not None

    def test_get_batch_data_and_markers_from_polars_dataframe(self, sample_dict):
        engine = DuckDBExecutionEngine()
        batch_data, _markers = engine.get_batch_data_and_markers(
            RuntimeDataBatchSpec(batch_data=_make_polars_dataframe(sample_dict))
        )
        assert batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_unsupported_batch_data_type_raises(self):
        engine = DuckDBExecutionEngine()
        with pytest.raises(gx_exceptions.GreatExpectationsError):
            engine.load_batch_data("batch1", [1, 2, 3])

    def test_pyarrow_ingest_never_touches_pandas(self, sample_dict, mocker):
        # pyarrow.Table is an immutable extension type, so its methods can't be mocked
        # directly; asserting `from_df` is untouched is the meaningful check here, since
        # that's the only place this engine would materialize a pandas DataFrame.
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", pa.table(sample_dict))

        from_df_spy.assert_not_called()
        assert engine.batch_manager.active_batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_polars_ingest_never_touches_pandas(self, sample_dict, mocker):
        dataframe = _make_polars_dataframe(sample_dict)
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")
        to_pandas_spy = mocker.spy(pl.DataFrame, "to_pandas")

        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", dataframe)

        from_df_spy.assert_not_called()
        to_pandas_spy.assert_not_called()
        assert engine.batch_manager.active_batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_duckdb_relation_ingest_never_touches_pandas(self, sample_dict, mocker):
        from_df_spy = mocker.patch.object(duckdb.DuckDBPyConnection, "from_df")

        source_relation = duckdb.connect(":memory:").from_arrow(pa.table(sample_dict))
        engine = DuckDBExecutionEngine()
        engine.load_batch_data("batch1", source_relation)

        from_df_spy.assert_not_called()
        assert engine.batch_manager.active_batch_data.relation.fetchall() == EXPECTED_ROWS

    def test_pandas_ingest_still_uses_from_df(self, sample_dict, mocker):
        # Baseline: pandas is the one format DuckDB can't scan zero-copy, so this is the
        # one case where `from_df` should actually run. Capture the real bound method
        # before patching so the spy still does the real conversion.
        engine = DuckDBExecutionEngine()
        real_from_df = engine.connection.from_df
        from_df_spy = mocker.patch.object(
            duckdb.DuckDBPyConnection, "from_df", side_effect=real_from_df
        )

        engine.load_batch_data("batch1", pd.DataFrame(sample_dict))

        from_df_spy.assert_called_once()
        assert engine.batch_manager.active_batch_data.relation.fetchall() == EXPECTED_ROWS
