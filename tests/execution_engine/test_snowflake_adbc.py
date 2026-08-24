from __future__ import annotations

import base64

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.execution_engine.snowflake_adbc import (
    ADBCQueryError,
    SnowflakeADBCArrowBatchSource,
    SnowflakeADBCConfig,
)

pytestmark = pytest.mark.unit


def _key_pair_config(**kwargs) -> SnowflakeADBCConfig:
    defaults = {
        "account": "org-account",
        "username": "gx_user",
        "database": "db",
        "schema": "schema",
        "warehouse": "warehouse",
        "role": "role",
        "private_key_path": "/keys/rsa_key.p8",
    }
    defaults.update(kwargs)
    return SnowflakeADBCConfig(**defaults)


class FakeStatement:
    def __init__(self) -> None:
        self.options = {}

    def set_options(self, **options) -> None:
        self.options.update(options)


class FakeCursor:
    def __init__(self, reader=None) -> None:
        self.adbc_statement = FakeStatement()
        self.reader = reader or pa.RecordBatchReader.from_batches(
            pa.schema([("value", pa.int64())]),
            [pa.record_batch([[1, 2]], names=["value"])],
        )
        self.executions = []
        self.closed = False
        self.cancelled = False

    def execute(self, sql, parameters=None) -> None:
        self.executions.append((sql, parameters))

    def fetch_record_batch(self):
        return self.reader

    def adbc_cancel(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor
        self.closed = False

    def cursor(self) -> FakeCursor:
        return self._cursor

    def close(self) -> None:
        self.closed = True


def test_external_browser_options_do_not_require_password() -> None:
    config = SnowflakeADBCConfig(
        account="org-account",
        username="gx_user",
        database="db",
        schema="schema",
        warehouse="warehouse",
        role="role",
        auth_type="external_browser",
    )

    options = config.database_options()

    assert options["adbc.snowflake.sql.auth_type"] == "auth_ext_browser"
    assert options["username"] == "gx_user"
    assert "password" not in options
    assert not any("private_key" in key for key in options)


def test_inline_base64_pkcs1_key_is_converted_to_pkcs8() -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    pkcs1 = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    config = _key_pair_config(
        private_key_path=None,
        private_key=base64.b64encode(pkcs1).decode(),
    )

    value = config.database_options()[
        "adbc.snowflake.sql.client_option.jwt_private_key_pkcs8_value"
    ]

    assert value.startswith("-----BEGIN PRIVATE KEY-----")
    assert "PRIVATE KEY" not in repr(config)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"private_key_path": None}, "exactly one"),
        ({"private_key": "key"}, "exactly one"),
        (
            {
                "auth_type": "password",
                "private_key_path": None,
            },
            "requires password",
        ),
        ({"result_queue_size": 0}, "greater than zero"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        _key_pair_config(**kwargs)


def test_execute_returns_owned_record_batch_stream(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)
    connect_calls = []

    def connect(**kwargs):
        connect_calls.append(kwargs)
        return connection

    monkeypatch.setattr(
        "great_expectations.execution_engine.snowflake_adbc.adbc_dbapi.connect",
        connect,
    )
    source = SnowflakeADBCArrowBatchSource(_key_pair_config())

    with source.execute(
        "SELECT value FROM source WHERE value > ?",
        (0,),
        query_tag="gx_validation_123",
    ) as stream:
        assert [batch.to_pydict() for batch in stream] == [{"value": [1, 2]}]
        assert stream.metadata.query_tag == "gx_validation_123"
        stream.cancel()

    assert connect_calls[0]["driver"] == "snowflake"
    assert cursor.executions == [("SELECT value FROM source WHERE value > ?", (0,))]
    assert cursor.adbc_statement.options == {
        "adbc.rpc.result_queue_size": "8",
        "adbc.snowflake.rpc.prefetch_concurrency": "2",
        "adbc.snowflake.statement.query_tag": "gx_validation_123",
    }
    assert cursor.cancelled
    assert cursor.closed
    assert connection.closed


def test_source_close_releases_outstanding_stream(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)
    monkeypatch.setattr(
        "great_expectations.execution_engine.snowflake_adbc.adbc_dbapi.connect",
        lambda **_: connection,
    )
    source = SnowflakeADBCArrowBatchSource(_key_pair_config())

    stream = source.execute("SELECT 1")
    source.close()

    assert cursor.closed
    assert connection.closed
    with pytest.raises(RuntimeError, match="stream is closed"):
        _ = stream.reader


def test_failed_cancellation_still_closes_stream_resources(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)

    def fail_cancel() -> None:
        raise RuntimeError("cancel failed")

    cursor.adbc_cancel = fail_cancel
    monkeypatch.setattr(
        "great_expectations.execution_engine.snowflake_adbc.adbc_dbapi.connect",
        lambda **_: connection,
    )
    source = SnowflakeADBCArrowBatchSource(_key_pair_config())

    with pytest.raises(RuntimeError, match="cancel failed"):
        with source.execute("SELECT 1") as stream:
            stream.cancel()

    assert cursor.closed
    assert connection.closed


def test_execute_translates_driver_error_and_cleans_up(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)

    def fail(_sql, _parameters=None) -> None:
        raise ValueError("bad query")

    cursor.execute = fail
    monkeypatch.setattr(
        "great_expectations.execution_engine.snowflake_adbc.adbc_dbapi.connect",
        lambda **_: connection,
    )
    source = SnowflakeADBCArrowBatchSource(_key_pair_config())

    with pytest.raises(ADBCQueryError, match="query execution failed") as exc_info:
        source.execute("INVALID")

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert cursor.closed
    assert connection.closed
