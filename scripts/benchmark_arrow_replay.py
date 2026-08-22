"""Benchmark replay strategies for a one-shot Arrow RecordBatchReader.

Examples:
    uv run python3 scripts/benchmark_arrow_replay.py --all --rows 5000000
    uv run python3 scripts/benchmark_arrow_replay.py --mode ipc --rows 50000000
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np

from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.execution_engine.arrow_replay import ArrowIPCReplay

MODES = ("arrow_table", "ipc", "duckdb")


def _reader(rows: int, batch_rows: int) -> pa.RecordBatchReader:
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("value", pa.float64()),
            pa.field("group_id", pa.int32()),
        ]
    )

    def batches():
        for offset in range(0, rows, batch_rows):
            size = min(batch_rows, rows - offset)
            identifiers = np.arange(offset, offset + size, dtype=np.int64)
            yield pa.RecordBatch.from_arrays(
                [
                    pa.array(identifiers),
                    pa.array((identifiers % 10_000).astype(np.float64)),
                    pa.array((identifiers % 1_000).astype(np.int32)),
                ],
                schema=schema,
            )

    return pa.RecordBatchReader.from_batches(schema, batches())


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _scan(relation: duckdb.DuckDBPyRelation, scans: int) -> tuple[float, tuple]:
    started = time.perf_counter()
    result = ()
    for _ in range(scans):
        result = relation.aggregate(
            "count(*) AS rows, sum(value) AS total, avg(value) AS mean, "
            "count(DISTINCT group_id) AS groups, min(id) AS min_id, max(id) AS max_id"
        ).fetchone()
    return time.perf_counter() - started, result


def _run(
    mode: str,
    rows: int,
    batch_rows: int,
    scans: int,
    temp_directory: str | None,
) -> dict:
    connection = duckdb.connect()
    reader = _reader(rows, batch_rows)
    replay = None
    arrow_table = None
    artifact_bytes = 0

    started = time.perf_counter()
    if mode == "arrow_table":
        arrow_table = reader.read_all()
        relation = connection.from_arrow(arrow_table)
        logical_arrow_bytes = arrow_table.nbytes
    elif mode == "ipc":
        replay = ArrowIPCReplay.from_reader(reader, directory=temp_directory)
        relation = replay.to_duckdb_relation(connection)
        logical_arrow_bytes = replay.stats.arrow_bytes
        artifact_bytes = replay.stats.file_bytes
    elif mode == "duckdb":
        # DuckDB's replacement scan resolves this Python variable from the SQL below.
        scan_relation = connection.from_arrow(reader)  # noqa: F841 # FIXME CoP
        connection.execute("CREATE TEMP TABLE benchmark_batch AS SELECT * FROM scan_relation")
        relation = connection.table("benchmark_batch")
        logical_arrow_bytes = rows * (8 + 8 + 4)
    else:
        raise ValueError(f"Unsupported mode: {mode}")  # noqa: TRY003 # FIXME CoP
    ingest_seconds = time.perf_counter() - started

    scan_seconds, result = _scan(relation, scans)
    output = {
        "mode": mode,
        "rows": rows,
        "batch_rows": batch_rows,
        "scans": scans,
        "logical_arrow_bytes": logical_arrow_bytes,
        "artifact_bytes": artifact_bytes,
        "ingest_seconds": ingest_seconds,
        "scan_seconds": scan_seconds,
        "total_seconds": ingest_seconds + scan_seconds,
        "peak_rss_bytes": _peak_rss_bytes(),
        "result": result,
    }

    del relation
    if replay is not None:
        replay.close()
    del arrow_table
    connection.close()
    return output


def _run_all(args: argparse.Namespace) -> None:
    results = []
    with tempfile.TemporaryDirectory(prefix="gx-arrow-benchmark-") as temp_directory:
        for mode in MODES:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                mode,
                "--rows",
                str(args.rows),
                "--batch-rows",
                str(args.batch_rows),
                "--scans",
                str(args.scans),
                "--temp-directory",
                temp_directory,
            ]
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            results.append(json.loads(completed.stdout))
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--rows", type=int, default=5_000_000)
    parser.add_argument("--batch-rows", type=int, default=250_000)
    parser.add_argument("--scans", type=int, default=5)
    parser.add_argument("--temp-directory")
    args = parser.parse_args()
    if args.all:
        _run_all(args)
        return
    if args.mode is None:
        parser.error("one of --mode or --all is required")
    print(json.dumps(_run(args.mode, args.rows, args.batch_rows, args.scans, args.temp_directory)))


if __name__ == "__main__":
    main()
