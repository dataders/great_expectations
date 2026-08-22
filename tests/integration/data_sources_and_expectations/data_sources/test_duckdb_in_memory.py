from __future__ import annotations

import numpy as np
import pytest

from great_expectations import get_context
from great_expectations.compatibility.pyarrow import pyarrow as pa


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
