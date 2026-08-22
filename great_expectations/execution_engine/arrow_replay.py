from __future__ import annotations

import contextlib
import tempfile
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from great_expectations.compatibility.pyarrow import pyarrow as pa

if TYPE_CHECKING:
    from types import TracebackType

    from typing_extensions import Self

    from great_expectations.compatibility.duckdb import duckdb


ArrowIPCCompression = Literal["lz4", "zstd"]


def _close_ipc_source(source, path: Path, delete_on_close: bool) -> None:
    with contextlib.suppress(Exception):
        source.close()
    if delete_on_close:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


@dataclass(frozen=True)
class ArrowIPCReplayStats:
    rows: int
    record_batches: int
    arrow_bytes: int
    file_bytes: int


class ArrowIPCReplay:
    """Replay a one-shot Arrow reader from a memory-mapped IPC file.

    Incoming record batches are serialized once using Arrow's random-access IPC file
    format. The resulting file is memory-mapped and exposed to DuckDB as a PyArrow
    table whose buffers remain file-backed. Keep this object alive for at least as
    long as any DuckDB relation created from :meth:`to_duckdb_relation`.
    """

    def __init__(  # noqa: PLR0913 # FIXME CoP
        self,
        *,
        path: Path,
        source,
        ipc_reader,
        table,
        stats: ArrowIPCReplayStats,
        delete_on_close: bool,
    ) -> None:
        self._path = path
        self._source = source
        self._ipc_reader = ipc_reader
        self._table = table
        self._stats = stats
        self._delete_on_close = delete_on_close
        self._closed = False
        self._finalizer = weakref.finalize(
            self,
            _close_ipc_source,
            source,
            path,
            delete_on_close,
        )

    @classmethod
    def from_reader(
        cls,
        reader,
        *,
        directory: str | Path | None = None,
        compression: ArrowIPCCompression | None = None,
        delete_on_close: bool = True,
    ) -> ArrowIPCReplay:
        directory_path = Path(directory) if directory is not None else None
        if directory_path is not None:
            directory_path.mkdir(parents=True, exist_ok=True)

        temporary_file = tempfile.NamedTemporaryFile(
            prefix="gx-arrow-replay-",
            suffix=".arrow",
            dir=directory_path,
            delete=False,
        )
        path = Path(temporary_file.name)
        temporary_file.close()

        rows = 0
        record_batches = 0
        arrow_bytes = 0
        source = None
        try:
            options = pa.ipc.IpcWriteOptions(compression=compression)
            with pa.OSFile(str(path), "wb") as sink:
                with pa.ipc.new_file(sink, reader.schema, options=options) as writer:
                    for batch in reader:
                        writer.write_batch(batch)
                        rows += batch.num_rows
                        record_batches += 1
                        arrow_bytes += batch.nbytes

            source = pa.memory_map(str(path), "r")
            ipc_reader = pa.ipc.open_file(source)
            table = ipc_reader.read_all()
            stats = ArrowIPCReplayStats(
                rows=rows,
                record_batches=record_batches,
                arrow_bytes=arrow_bytes,
                file_bytes=path.stat().st_size,
            )
            return cls(
                path=path,
                source=source,
                ipc_reader=ipc_reader,
                table=table,
                stats=stats,
                delete_on_close=delete_on_close,
            )
        except BaseException:
            if source is not None:
                with contextlib.suppress(Exception):
                    source.close()
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
            raise
        finally:
            close_reader = getattr(reader, "close", None)
            if close_reader is not None:
                with contextlib.suppress(Exception):
                    close_reader()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def table(self):
        if self._closed:
            raise RuntimeError("Arrow IPC replay is closed")  # noqa: TRY003 # FIXME CoP
        return self._table

    @property
    def stats(self) -> ArrowIPCReplayStats:
        return self._stats

    def to_duckdb_relation(self, connection: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
        return connection.from_arrow(self.table)

    def close(self) -> None:
        if self._closed:
            return
        self._table = None
        self._ipc_reader = None
        self._source = None
        self._finalizer()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
