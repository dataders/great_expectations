from __future__ import annotations

import duckdb
import pytest

from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.execution_engine.arrow_replay import ArrowIPCReplay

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
    del relation
    replay.close()
    assert not path.exists()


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
