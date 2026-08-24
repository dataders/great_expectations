from __future__ import annotations

import numpy as np
import pytest

from great_expectations import get_context
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.core import ExpectationSuite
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


@pytest.mark.integration
@pytest.mark.duckdb
def test_arrow_record_batch_remains_zero_copy_through_validation() -> None:
    values = np.array([1, 2, 3], dtype=np.int64)
    record_batch = pa.record_batch({"value": values})
    assert record_batch.column(0).buffers()[1].address == values.__array_interface__["data"][0]

    context = get_context(mode="ephemeral")
    datasource = context.data_sources.add_duckdb(name="duckdb-arrow-record-batch")
    try:
        asset = datasource.add_dataframe_asset(name="in-memory")
        validator = context.get_validator(
            batch_request=asset.build_batch_request(options={"dataframe": record_batch})
        )

        # Mutating the source buffer after DuckDB creates its relation must be visible to
        # validation. If GX or DuckDB had copied the Arrow data, the mean would remain 2.0.
        values[0] = 99
        result = validator.expect_column_mean_to_be_between(
            column="value", min_value=34, max_value=35
        )
        assert result.success
        assert result.result["observed_value"] == pytest.approx(104 / 3)
    finally:
        execution_engine = datasource.execution_engine
        if execution_engine is not None:
            execution_engine.close()


@pytest.mark.integration
@pytest.mark.duckdb
def test_local_file_projection_and_filter_feed_duckdb_validation(tmp_path) -> None:
    path = tmp_path / "values.csv"
    path.write_text("id,value,unused\n1,10,x\n2,20,y\n3,30,z\n")
    context = get_context(mode="ephemeral")
    datasource = context.data_sources.add_duckdb(name="duckdb-local-pushdown")
    try:
        asset = datasource.add_csv_asset(name="values", path=str(path))
        request = asset.build_batch_request(
            options={
                "columns": ["value"],
                "row_filter": ComparisonPredicate(
                    ColumnReference("value"),
                    ComparisonOperator.GREATER_THAN_OR_EQUAL,
                    20,
                ),
            }
        )
        validator = context.get_validator(batch_request=request)

        assert validator.expect_table_row_count_to_equal(2).success
        result = validator.expect_column_mean_to_be_between(
            column="value", min_value=25, max_value=25
        )
        assert result.success
        assert result.result["observed_value"] == 25.0
    finally:
        execution_engine = datasource.execution_engine
        if execution_engine is not None:
            execution_engine.close()


@pytest.mark.integration
@pytest.mark.duckdb
def test_suite_projection_is_planned_before_local_file_acquisition(tmp_path) -> None:
    path = tmp_path / "suite-values.csv"
    path.write_text("id,value,unused\n1,10,x\n2,20,y\n3,30,z\n")
    suite = ExpectationSuite(
        name="projected-suite",
        expectations=[
            ExpectTableRowCountToEqual(value=3),
            ExpectColumnMeanToBeBetween(column="value", min_value=20, max_value=20),
        ],
    )
    context = get_context(mode="ephemeral")
    datasource = context.data_sources.add_duckdb(name="duckdb-suite-pushdown")
    try:
        asset = datasource.add_csv_asset(name="values", path=str(path))
        validator = context.get_validator(
            expectation_suite=suite,
            batch_request=asset.build_batch_request(),
        )
        batch_data = datasource.get_execution_engine().batch_manager.active_batch_data

        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.columns == ["value"]
        result = validator.validate()
        assert result.success
    finally:
        execution_engine = datasource.execution_engine
        if execution_engine is not None:
            execution_engine.close()


@pytest.mark.integration
@pytest.mark.duckdb
def test_shared_suite_condition_is_filtered_before_local_file_materialization(tmp_path) -> None:
    path = tmp_path / "condition-values.csv"
    path.write_text("id,value,name,active,unused\n1,10,x,true,a\n2,20,,false,b\n3,30,z,true,c\n")
    condition = Column("active") == True  # noqa: E712
    suite = ExpectationSuite(
        name="filtered-suite",
        expectations=[
            ExpectColumnMeanToBeBetween(
                column="value",
                min_value=20,
                max_value=20,
                row_condition=condition,
            ),
            ExpectColumnValuesToNotBeNull(column="name", row_condition=condition),
        ],
    )
    context = get_context(mode="ephemeral")
    datasource = context.data_sources.add_duckdb(name="duckdb-suite-filter")
    try:
        asset = datasource.add_csv_asset(name="values", path=str(path))
        validator = context.get_validator(
            expectation_suite=suite,
            batch_request=asset.build_batch_request(),
        )
        batch_data = datasource.get_execution_engine().batch_manager.active_batch_data

        assert isinstance(batch_data, DuckDBBatchData)
        assert batch_data.relation.columns == ["value", "active", "name"]
        assert batch_data.relation.fetchall() == [(10, True, "x"), (30, True, "z")]
        assert validator.validate().success
    finally:
        execution_engine = datasource.execution_engine
        if execution_engine is not None:
            execution_engine.close()
