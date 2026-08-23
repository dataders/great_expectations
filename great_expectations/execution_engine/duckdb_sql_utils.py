from __future__ import annotations

import base64
from typing import Any

from great_expectations.execution_engine.metric_execution_plan import ScalarType, ScalarValue


def quote_ident(name: str) -> str:
    """Quote a DuckDB identifier (column/table name), escaping embedded double quotes.

    DuckDB, like Postgres, uses double quotes for identifiers, so this must not be
    confused with `sql_literal`, which quotes *values* with single quotes.
    """
    return '"' + name.replace('"', '""') + '"'


def sql_literal(  # noqa: C901, PLR0911 # FIXME CoP
    value: Any, *, dialect: str = "duckdb"
) -> str:
    """Render a Python value as a DuckDB SQL literal.

    Metric partials build raw SQL text (see DuckDBExecutionEngine.resolve_metric_bundle),
    so every value interpolated into a query must go through here rather than an f-string
    to avoid SQL-injection-shaped bugs from user-controlled values such as `in_set`
    members or regex patterns.
    """
    if isinstance(value, ScalarValue):
        kind = value.data_type.kind
        raw_value = value.value
        if kind is ScalarType.NULL:
            return "NULL"
        if kind is ScalarType.BOOLEAN:
            return "TRUE" if raw_value else "FALSE"
        if kind in (ScalarType.INTEGER, ScalarType.FLOAT, ScalarType.DECIMAL):
            return str(raw_value)
        escaped = str(raw_value).replace("'", "''")
        if kind is ScalarType.DATE:
            return f"DATE '{escaped}'"
        if kind is ScalarType.TIME:
            return f"TIME '{escaped}'"
        if kind is ScalarType.TIMESTAMP:
            return f"TIMESTAMP '{escaped}'"
        if kind is ScalarType.BINARY:
            hex_value = base64.b64decode(str(raw_value)).hex()
            if dialect == "snowflake":
                return f"TO_BINARY('{hex_value}', 'HEX')"
            return f"from_hex('{hex_value}')"
        return f"'{escaped}'"
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def sql_literal_list(values: Any, *, dialect: str = "duckdb") -> str:
    """Render an iterable of Python values as a parenthesized DuckDB SQL literal list."""
    return "(" + ", ".join(sql_literal(v, dialect=dialect) for v in values) + ")"
