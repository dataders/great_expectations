from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import great_expectations as gx
from great_expectations.compatibility.pyarrow import pyarrow as pa


def _pandas_validator(data: pd.DataFrame):
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas(name="pandas-parity")
    asset = datasource.add_dataframe_asset(name="values")
    request = asset.build_batch_request(options={"dataframe": data})
    return context.get_validator(batch_request=request)


def _duckdb_validator(data: pd.DataFrame):
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_duckdb(name="duckdb-parity")
    asset = datasource.add_dataframe_asset(name="values")
    request = asset.build_batch_request(options={"dataframe": pa.Table.from_pandas(data)})
    return context.get_validator(batch_request=request)


def _sqlite_validator(data: pd.DataFrame, database_path: Path):
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("CREATE TABLE parity (id INTEGER, value REAL, other REAL, label TEXT)")
        connection.executemany(
            "INSERT INTO parity VALUES (?, ?, ?, ?)",
            data.itertuples(index=False, name=None),
        )
        connection.commit()
    finally:
        connection.close()

    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_sqlite(
        name="sqlite-parity",
        connection_string=f"sqlite:///{database_path}",
    )
    asset = datasource.add_table_asset(name="values", table_name="parity")
    return context.get_validator(batch_request=asset.build_batch_request())


def _observable_result(result) -> dict[str, Any]:
    keys = (
        "observed_value",
        "element_count",
        "unexpected_count",
        "missing_count",
        "unexpected_percent",
        "unexpected_percent_total",
        "unexpected_percent_nonmissing",
    )
    return {
        "success": result.success,
        **{key: result.result[key] for key in keys if key in result.result},
    }


@pytest.mark.integration
@pytest.mark.duckdb
@pytest.mark.sqlite
def test_typed_duckdb_expectations_match_pandas_and_sqlalchemy(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "value": [1.0, 2.0, 3.0, None, 10.0],
            "other": [1.0, 0.0, 4.0, None, None],
            "label": ["apple", "banana", "apricot", None, "cherry"],
        }
    )
    validators = (
        _duckdb_validator(data),
        _pandas_validator(data),
        _sqlite_validator(data, tmp_path / "parity.db"),
    )
    expectation_calls = (
        ("expect_table_row_count_to_equal", {"value": 5}),
        (
            "expect_column_min_to_be_between",
            {"column": "value", "min_value": 1, "max_value": 1},
        ),
        (
            "expect_column_max_to_be_between",
            {"column": "value", "min_value": 10, "max_value": 10},
        ),
        (
            "expect_column_mean_to_be_between",
            {"column": "value", "min_value": 4, "max_value": 4},
        ),
        (
            "expect_column_median_to_be_between",
            {"column": "value", "min_value": 2.5, "max_value": 2.5},
        ),
        (
            "expect_column_sum_to_be_between",
            {"column": "value", "min_value": 16, "max_value": 16},
        ),
        ("expect_column_values_to_not_be_null", {"column": "value"}),
        (
            "expect_column_values_to_be_between",
            {"column": "value", "min_value": 2, "max_value": 3},
        ),
        (
            "expect_column_values_to_be_in_set",
            {"column": "value", "value_set": [1, 3]},
        ),
        (
            "expect_column_pair_values_to_be_equal",
            {"column_A": "value", "column_B": "other"},
        ),
        (
            "expect_column_pair_values_to_be_equal",
            {
                "column_A": "value",
                "column_B": "other",
                "ignore_row_if": "either_value_is_missing",
            },
        ),
        (
            "expect_column_pair_values_to_be_equal",
            {
                "column_A": "value",
                "column_B": "other",
                "ignore_row_if": "neither",
            },
        ),
        (
            "expect_column_pair_values_a_to_be_greater_than_b",
            {
                "column_A": "value",
                "column_B": "other",
                "or_equal": True,
                "ignore_row_if": "either_value_is_missing",
            },
        ),
    )

    for expectation_name, kwargs in expectation_calls:
        results = [
            _observable_result(getattr(validator, expectation_name)(**kwargs))
            for validator in validators
        ]
        assert results[0] == results[1] == results[2], expectation_name
