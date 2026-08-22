from __future__ import annotations

import contextlib
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from types import TracebackType

    from typing_extensions import Self

    from great_expectations.compatibility.pyarrow import pyarrow as pa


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
