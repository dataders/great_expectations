from __future__ import annotations

import contextlib
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from types import TracebackType

    from typing_extensions import Self

    from great_expectations.compatibility.pyarrow import pyarrow as pa
    from great_expectations.execution_engine.metric_execution_plan import PredicateExpression


@dataclass(frozen=True)
class SourceCapabilities:
    """Pushdowns supported by an Arrow-producing source."""

    projection: bool = False
    filtering: bool = False

    def require(self, request: ExtractionRequest) -> None:
        if request.columns and not self.projection:
            raise NotImplementedError("source does not support projection pushdown")
        if request.predicate is not None and not self.filtering:
            raise NotImplementedError("source does not support filter pushdown")


@dataclass(frozen=True)
class ExtractionRequest:
    """Columns and rows required from a source before DuckDB execution."""

    columns: tuple[str, ...] = ()
    predicate: PredicateExpression | None = None
    limit: int | None = None

    def __post_init__(self) -> None:
        if any(not column for column in self.columns):
            raise ValueError("projection columns must not be empty")  # noqa: TRY003 # FIXME CoP
        if len(self.columns) != len(set(self.columns)):
            raise ValueError("projection columns must be unique")  # noqa: TRY003 # FIXME CoP
        if self.limit is not None and self.limit <= 0:
            raise ValueError("extraction limit must be greater than zero")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class ArrowQueryMetadata:
    """Transport metadata that survives after an Arrow result is consumed."""

    query_tag: str | None = None
    query_id: str | None = None


def _close_quietly(resources: tuple[Any, ...]) -> None:
    for resource in resources:
        with contextlib.suppress(Exception):
            resource.close()


class ArrowQueryStream:
    """A RecordBatchReader plus the cursor/connection resources that feed it.

    Closing the stream releases all three resources. The finalizer is defensive;
    normal callers should use this object as a context manager or call ``close``.
    """

    def __init__(
        self,
        *,
        reader: pa.RecordBatchReader,
        cursor: Any,
        connection: Any,
        metadata: ArrowQueryMetadata | None = None,
    ) -> None:
        self._reader = reader
        self._cursor = cursor
        self._connection = connection
        self._metadata = metadata or ArrowQueryMetadata()
        self._closed = False
        self._resources = (reader, cursor, connection)
        self._finalizer = weakref.finalize(self, _close_quietly, self._resources)

    @property
    def reader(self) -> pa.RecordBatchReader:
        if self._closed:
            raise RuntimeError("Arrow query stream is closed")  # noqa: TRY003 # FIXME CoP
        return self._reader

    @property
    def metadata(self) -> ArrowQueryMetadata:
        return self._metadata

    def cancel(self) -> None:
        """Request cancellation at statement scope, falling back to connection scope."""
        if self._closed:
            return
        cancel = getattr(self._cursor, "adbc_cancel", None)
        if cancel is None:
            cancel = getattr(self._connection, "adbc_cancel", None)
        if cancel is None:
            raise NotImplementedError("ADBC driver does not expose cancellation")
        cancel()

    def close(self) -> None:
        if self._closed:
            return
        self._finalizer.detach()
        first_error: Exception | None = None
        for resource in self._resources:
            try:
                resource.close()
            except Exception as error:
                if first_error is None:
                    first_error = error
        self._closed = True
        if first_error is not None:
            raise first_error

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        return iter(self.reader)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_value is None:
            self.close()
        else:
            with contextlib.suppress(Exception):
                self.close()


class ArrowBatchSource(Protocol):
    """Transport-neutral contract for database results delivered as Arrow batches."""

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        query_tag: str | None = None,
    ) -> ArrowQueryStream: ...

    def test_connection(self) -> None: ...

    def close(self) -> None: ...
