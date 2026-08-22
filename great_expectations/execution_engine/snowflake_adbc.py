from __future__ import annotations

import base64
import contextlib
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from cryptography.hazmat.primitives import serialization

from great_expectations.compatibility.adbc import adbc_dbapi
from great_expectations.compatibility.typing_extensions import override
from great_expectations.execution_engine.arrow_batch_source import (
    ArrowBatchSource,
    ArrowQueryMetadata,
    ArrowQueryStream,
)

SnowflakeADBCAuthType = Literal["external_browser", "key_pair", "password"]


class ADBCQueryError(RuntimeError):
    """A stable GX-facing wrapper around driver-manager and driver errors."""

    def __init__(self, operation: str, error: Exception) -> None:
        self.operation = operation
        self.status_code = getattr(error, "status_code", None)
        status = f" ({self.status_code})" if self.status_code is not None else ""
        super().__init__(f"ADBC {operation} failed{status}: {error}")


def _decode_private_key(value: str | bytes) -> bytes:
    raw = value.encode() if isinstance(value, str) else value
    if b"-----BEGIN" in raw:
        return raw
    try:
        return base64.b64decode(raw, validate=True)
    except ValueError as error:
        raise ValueError(  # noqa: TRY003 # FIXME CoP
            "private_key must be PEM/DER bytes or valid base64"
        ) from error


def _private_key_as_pkcs8_pem(value: str | bytes, passphrase: str | None) -> str:
    raw = _decode_private_key(value)
    password = passphrase.encode() if passphrase else None
    try:
        key = serialization.load_pem_private_key(raw, password=password)
    except ValueError:
        key = serialization.load_der_private_key(raw, password=password)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()


@dataclass(frozen=True)
class SnowflakeADBCConfig:
    account: str
    username: str
    database: str
    schema: str
    warehouse: str
    role: str
    auth_type: SnowflakeADBCAuthType = "key_pair"
    password: str | None = field(default=None, repr=False)
    private_key: str | bytes | None = field(default=None, repr=False)
    private_key_path: str | Path | None = None
    private_key_passphrase: str | None = field(default=None, repr=False)
    driver: str = "snowflake"
    application_name: str = "great_expectations_core"
    stream_retry_enabled: bool = True
    use_high_precision: bool = True
    max_timestamp_precision: Literal[
        "nanoseconds", "nanoseconds_error_on_overflow", "microseconds"
    ] = "nanoseconds_error_on_overflow"
    result_queue_size: int = 8
    prefetch_concurrency: int = 2
    options: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.result_queue_size < 1:
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                "result_queue_size must be greater than zero"
            )
        if self.prefetch_concurrency < 1:
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                "prefetch_concurrency must be greater than zero"
            )
        if self.auth_type == "password" and self.password is None:
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                "password authentication requires password"
            )
        if self.auth_type == "key_pair":
            key_sources = sum(
                source is not None for source in (self.private_key, self.private_key_path)
            )
            if key_sources != 1:
                raise ValueError(  # noqa: TRY003 # FIXME CoP
                    "key-pair authentication requires exactly one of private_key or "
                    "private_key_path"
                )

    def database_options(self) -> dict[str, str]:
        auth_types = {
            "external_browser": "auth_ext_browser",
            "key_pair": "auth_jwt",
            "password": "auth_snowflake",
        }
        options = dict(self.options)
        options.update(
            {
                "username": self.username,
                "adbc.snowflake.sql.account": self.account,
                "adbc.snowflake.sql.db": self.database,
                "adbc.snowflake.sql.schema": self.schema,
                "adbc.snowflake.sql.warehouse": self.warehouse,
                "adbc.snowflake.sql.role": self.role,
                "adbc.snowflake.sql.auth_type": auth_types[self.auth_type],
                "adbc.snowflake.sql.client_option.app_name": self.application_name,
                "adbc.snowflake.sql.client_option.stream_retry_enabled": str(
                    self.stream_retry_enabled
                ).lower(),
                "adbc.snowflake.sql.client_option.use_high_precision": str(
                    self.use_high_precision
                ).lower(),
                "adbc.snowflake.sql.client_option.max_timestamp_precision": (
                    self.max_timestamp_precision
                ),
            }
        )
        if self.auth_type == "password":
            assert self.password is not None
            options["password"] = self.password
        elif self.auth_type == "key_pair":
            if self.private_key_path is not None:
                options["adbc.snowflake.sql.client_option.jwt_private_key"] = str(
                    Path(self.private_key_path).expanduser()
                )
            else:
                assert self.private_key is not None
                options["adbc.snowflake.sql.client_option.jwt_private_key_pkcs8_value"] = (
                    _private_key_as_pkcs8_pem(
                        self.private_key,
                        self.private_key_passphrase,
                    )
                )
        return options

    def statement_options(self, query_tag: str | None = None) -> dict[str, str]:
        options = {
            "adbc.rpc.result_queue_size": str(self.result_queue_size),
            "adbc.snowflake.rpc.prefetch_concurrency": str(self.prefetch_concurrency),
        }
        if query_tag:
            options["adbc.snowflake.statement.query_tag"] = query_tag
        return options


class SnowflakeADBCArrowBatchSource(ArrowBatchSource):
    """Execute Snowflake SQL through ADBC and expose an owned Arrow result stream."""

    def __init__(self, config: SnowflakeADBCConfig) -> None:
        self._config = config
        self._streams: weakref.WeakSet[ArrowQueryStream] = weakref.WeakSet()
        self._closed = False

    @property
    def config(self) -> SnowflakeADBCConfig:
        return self._config

    @override
    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        query_tag: str | None = None,
    ) -> ArrowQueryStream:
        if self._closed:
            raise RuntimeError("Snowflake ADBC source is closed")  # noqa: TRY003 # FIXME CoP

        connection = None
        cursor = None
        try:
            connection = adbc_dbapi.connect(
                driver=self._config.driver,
                db_kwargs=self._config.database_options(),
            )
            cursor = connection.cursor()
            statement_options = self._config.statement_options(query_tag)
            if statement_options:
                cursor.adbc_statement.set_options(**statement_options)
            if parameters is None:
                cursor.execute(sql)
            else:
                cursor.execute(sql, parameters)
            reader = cursor.fetch_record_batch()
        except BaseException as error:
            for resource in (cursor, connection):
                if resource is not None:
                    with contextlib.suppress(Exception):
                        resource.close()
            if not isinstance(error, Exception):
                raise
            raise ADBCQueryError(  # noqa: TRY003 # FIXME CoP
                "query execution", error
            ) from error

        stream = ArrowQueryStream(
            reader=reader,
            cursor=cursor,
            connection=connection,
            metadata=ArrowQueryMetadata(query_tag=query_tag),
        )
        self._streams.add(stream)
        return stream

    @override
    def test_connection(self) -> None:
        with self.execute("SELECT 1", query_tag="gx_test_connection") as stream:
            for _batch in stream:
                pass

    @override
    def close(self) -> None:
        if self._closed:
            return
        first_error: Exception | None = None
        for stream in list(self._streams):
            try:
                stream.close()
            except Exception as error:
                if first_error is None:
                    first_error = error
        self._closed = True
        if first_error is not None:
            raise first_error
