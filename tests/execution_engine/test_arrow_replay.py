from __future__ import annotations

import gc
import stat
import weakref

import duckdb
import pytest

from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.execution_engine.arrow_replay import (
    ArrowIPCReplay,
    ArrowReplayLimitExceeded,
    ArrowReplayLimits,
)

pytestmark = pytest.mark.unit


def _reader():
    table = pa.table({"id": [1, 2, 3, 4], "value": [10.0, 20.0, 30.0, 40.0]})
    return pa.RecordBatchReader.from_batches(
        table.schema,
        table.to_batches(max_chunksize=2),
    )


def test_ipc_replay_is_memory_mapped_and_repeatable(tmp_path) -> None:
    replay = ArrowIPCReplay.from_reader(_reader(), directory=tmp_path)
    connection = duckdb.connect()
    relation = replay.to_duckdb_relation(connection)

    assert replay.path.exists()
    assert replay.stats.rows == 4
    assert replay.stats.record_batches == 2
    assert replay.stats.arrow_bytes > 0
    assert replay.stats.file_bytes > 0
    assert relation.aggregate("sum(value)").fetchone() == (100.0,)
    assert relation.aggregate("sum(value)").fetchone() == (100.0,)

    path = replay.path
    lifecycle = replay.lifecycle
    del relation
    replay.close()
    assert not path.exists()
    assert lifecycle.closed
    assert lifecycle.artifact_deleted
    assert lifecycle.cleanup_error is None


def test_ipc_replay_can_preserve_artifact(tmp_path) -> None:
    with ArrowIPCReplay.from_reader(_reader(), directory=tmp_path, delete_on_close=False) as replay:
        path = replay.path

    assert path.exists()
    path.unlink()


def test_closed_replay_rejects_new_relations(tmp_path) -> None:
    replay = ArrowIPCReplay.from_reader(_reader(), directory=tmp_path)
    replay.close()

    with pytest.raises(RuntimeError, match="replay is closed"):
        replay.to_duckdb_relation(duckdb.connect())


def test_abandoned_replay_finalizer_removes_artifact(tmp_path) -> None:
    replay = ArrowIPCReplay.from_reader(_reader(), directory=tmp_path)
    path = replay.path
    replay_ref = weakref.ref(replay)

    del replay
    gc.collect()

    assert replay_ref() is None
    assert not path.exists()


def test_interrupted_reader_removes_partial_artifact(tmp_path) -> None:
    schema = pa.schema([("id", pa.int64())])

    class InterruptedReader:
        def __init__(self) -> None:
            self.schema = schema

        def __iter__(self):
            yield pa.record_batch([[1, 2]], schema=schema)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ArrowIPCReplay.from_reader(InterruptedReader(), directory=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_ipc_artifact_is_user_readable_only(tmp_path) -> None:
    replay = ArrowIPCReplay.from_reader(_reader(), directory=tmp_path)
    try:
        assert stat.S_IMODE(replay.path.stat().st_mode) == 0o600
    finally:
        replay.close()


def test_arrow_byte_limit_aborts_and_removes_partial_artifact(tmp_path) -> None:
    with pytest.raises(ArrowReplayLimitExceeded, match="max_arrow_bytes"):
        ArrowIPCReplay.from_reader(
            _reader(),
            directory=tmp_path,
            limits=ArrowReplayLimits(max_arrow_bytes=1),
        )

    assert list(tmp_path.iterdir()) == []


def test_disk_reserve_limit_aborts_and_removes_partial_artifact(tmp_path, monkeypatch) -> None:
    class DiskUsage:
        total = 100
        used = 99
        free = 1

    monkeypatch.setattr(
        "great_expectations.execution_engine.arrow_replay.shutil.disk_usage",
        lambda _: DiskUsage(),
    )

    with pytest.raises(ArrowReplayLimitExceeded, match="minimum_free_disk_bytes"):
        ArrowIPCReplay.from_reader(
            _reader(),
            directory=tmp_path,
            limits=ArrowReplayLimits(minimum_free_disk_bytes=2),
        )

    assert list(tmp_path.iterdir()) == []


def test_abandoned_replay_records_successful_cleanup(tmp_path) -> None:
    replay = ArrowIPCReplay.from_reader(_reader(), directory=tmp_path)
    lifecycle = replay.lifecycle
    path = replay.path

    del replay
    gc.collect()

    assert lifecycle.closed
    assert lifecycle.artifact_deleted
    assert lifecycle.cleanup_error is None
    assert not path.exists()
