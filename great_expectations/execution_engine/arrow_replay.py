from __future__ import annotations

import contextlib
import shutil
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


class ArrowReplayLimitExceeded(RuntimeError):
    """Raised before replay is allowed to exhaust its configured local budget."""


@dataclass(frozen=True)
class ArrowReplayLimits:
    max_arrow_bytes: int | None = None
    minimum_free_disk_bytes: int = 0

    def __post_init__(self) -> None:
        if self.max_arrow_bytes is not None and self.max_arrow_bytes <= 0:
            raise ValueError("max_arrow_bytes must be greater than zero")  # noqa: TRY003 # FIXME CoP
        if self.minimum_free_disk_bytes < 0:
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                "minimum_free_disk_bytes must not be negative"
            )


@dataclass
class ArrowReplayLifecycle:
    closed: bool = False
    artifact_deleted: bool = False
    cleanup_error: str | None = None


def _close_ipc_source(
    source,
    path: Path,
    delete_on_close: bool,
    lifecycle: ArrowReplayLifecycle,
) -> None:
    cleanup_errors: list[str] = []
    try:
        source.close()
    except Exception as error:
        cleanup_errors.append(str(error))
    if delete_on_close:
        try:
            path.unlink()
            lifecycle.artifact_deleted = True
        except FileNotFoundError:
            lifecycle.artifact_deleted = True
        except Exception as error:
            cleanup_errors.append(str(error))
    lifecycle.cleanup_error = "; ".join(cleanup_errors) or None
    lifecycle.closed = True


@dataclass(frozen=True)
class ArrowIPCReplayStats:
    rows: int
    record_batches: int
    arrow_bytes: int
    file_bytes: int


def _enforce_replay_limits(
    limits: ArrowReplayLimits,
    *,
    next_arrow_bytes: int,
    directory: Path,
) -> None:
    if limits.max_arrow_bytes is not None and next_arrow_bytes > limits.max_arrow_bytes:
        raise ArrowReplayLimitExceeded(  # noqa: TRY003 # FIXME CoP
            f"Arrow replay exceeded max_arrow_bytes ({next_arrow_bytes} > {limits.max_arrow_bytes})"
        )
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < limits.minimum_free_disk_bytes:
        raise ArrowReplayLimitExceeded(  # noqa: TRY003 # FIXME CoP
            "Arrow replay disk free space fell below minimum_free_disk_bytes "
            f"({free_bytes} < {limits.minimum_free_disk_bytes})"
        )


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
        self._lifecycle = ArrowReplayLifecycle()
        self._finalizer = weakref.finalize(
            self,
            _close_ipc_source,
            source,
            path,
            delete_on_close,
            self._lifecycle,
        )

    @classmethod
    def from_reader(
        cls,
        reader,
        *,
        directory: str | Path | None = None,
        compression: ArrowIPCCompression | None = None,
        delete_on_close: bool = True,
        limits: ArrowReplayLimits | None = None,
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
        Path(path).chmod(0o600)
        limits = limits or ArrowReplayLimits()

        rows = 0
        record_batches = 0
        arrow_bytes = 0
        source = None
        try:
            options = pa.ipc.IpcWriteOptions(compression=compression)
            with pa.OSFile(str(path), "wb") as sink:
                with pa.ipc.new_file(sink, reader.schema, options=options) as writer:
                    for batch in reader:
                        next_arrow_bytes = arrow_bytes + batch.nbytes
                        _enforce_replay_limits(
                            limits,
                            next_arrow_bytes=next_arrow_bytes,
                            directory=path.parent,
                        )
                        writer.write_batch(batch)
                        rows += batch.num_rows
                        record_batches += 1
                        arrow_bytes = next_arrow_bytes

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

    @property
    def lifecycle(self) -> ArrowReplayLifecycle:
        return self._lifecycle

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
