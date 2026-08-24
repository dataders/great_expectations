from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional, Protocol

from great_expectations.core.batch import BatchData

if TYPE_CHECKING:
    import duckdb


class _Closeable(Protocol):
    def close(self) -> None: ...


@dataclass
class ReplayDiagnostics:
    strategy: str
    rows: int | None = None
    record_batches: int | None = None
    arrow_bytes: int | None = None
    storage_bytes: int | None = None
    artifact_path: str | None = None
    closed: bool = False
    cleanup_succeeded: bool | None = None


def _close_resources(
    resources: tuple[_Closeable, ...], diagnostics: ReplayDiagnostics | None
) -> None:
    cleanup_succeeded = True
    for resource in reversed(resources):
        try:
            resource.close()
        except Exception:
            cleanup_succeeded = False
        lifecycle = getattr(resource, "lifecycle", None)
        if lifecycle is not None and lifecycle.cleanup_error is not None:
            cleanup_succeeded = False
    if diagnostics is not None:
        diagnostics.closed = True
        diagnostics.cleanup_succeeded = cleanup_succeeded


class DuckDBBatchData(BatchData):
    """Wraps a DuckDB relation so it can be cached and re-queried as an execution engine batch.

    A `duckdb.DuckDBPyRelation` is a lazy, chainable query (comparable to a SQLAlchemy
    Selectable) rather than materialized data, so wrapping it here costs nothing until a
    metric actually executes it.
    """

    def __init__(
        self,
        execution_engine,
        relation: duckdb.DuckDBPyRelation,
        *,
        owned_resources: Iterable[_Closeable] = (),
        replay_diagnostics: ReplayDiagnostics | None = None,
    ) -> None:
        super().__init__(execution_engine=execution_engine)
        self._relation: Optional[duckdb.DuckDBPyRelation] = relation
        self._owned_resources = tuple(owned_resources)
        self._replay_diagnostics = replay_diagnostics
        self._closed = False
        self._finalizer = weakref.finalize(
            self,
            _close_resources,
            self._owned_resources,
            self._replay_diagnostics,
        )

    @property
    def relation(self) -> duckdb.DuckDBPyRelation:
        if self._closed or self._relation is None:
            raise RuntimeError("DuckDB batch data is closed")  # noqa: TRY003 # FIXME CoP
        return self._relation

    @property
    def replay_diagnostics(self) -> ReplayDiagnostics | None:
        return self._replay_diagnostics

    def close(self) -> None:
        """Release temporary tables or IPC files owned by this batch."""
        if self._closed:
            return
        self._relation = None
        self._finalizer()
        self._closed = True
