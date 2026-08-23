from __future__ import annotations

import contextlib
import datetime
import logging
import uuid
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple, cast

import great_expectations.exceptions as gx_exceptions
from great_expectations.compatibility.duckdb import duckdb
from great_expectations.compatibility.pandas import pandas as pd
from great_expectations.compatibility.polars import polars as pl
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.compatibility.typing_extensions import override
from great_expectations.core.batch import BatchMarkers
from great_expectations.core.batch_spec import (
    BatchSpec,
    PathBatchSpec,
    RuntimeDataBatchSpec,
)
from great_expectations.core.id_dict import IDDict
from great_expectations.execution_engine.arrow_batch_source import ArrowQueryStream
from great_expectations.execution_engine.arrow_replay import (
    ArrowIPCReplay,
    ArrowReplayLimitExceeded,
    ArrowReplayLimits,
)
from great_expectations.execution_engine.duckdb_batch_data import (
    DuckDBBatchData,
    ReplayDiagnostics,
)
from great_expectations.execution_engine.duckdb_metric_compiler import DuckDBMetricCompiler
from great_expectations.execution_engine.duckdb_sql_utils import (
    quote_ident,
    sql_literal,
    sql_literal_list,
)
from great_expectations.execution_engine.execution_engine import ExecutionEngine
from great_expectations.execution_engine.metric_execution_plan import (
    MetricExecutionPlan,
    MetricExpression,
    MetricPlanDiagnostics,
    PredicateExpression,
    ValidationPlan,
)
from great_expectations.expectations.row_conditions import (
    AndCondition,
    ComparisonCondition,
    Condition,
    NullityCondition,
    Operator,
    OrCondition,
    PassThroughCondition,
    deserialize_row_condition,
)
from great_expectations.util import convert_to_json_serializable  # noqa: TID251 # FIXME CoP

if TYPE_CHECKING:
    from great_expectations.execution_engine.execution_engine import (
        MetricComputationConfiguration,
    )
    from great_expectations.validator.computed_metric import MetricValue
    from great_expectations.validator.metric_configuration import MetricConfigurationID

logger = logging.getLogger(__name__)

_COMPARISON_OPERATOR_TO_SQL = {
    Operator.EQUAL: "=",
    Operator.NOT_EQUAL: "!=",
    Operator.LESS_THAN: "<",
    Operator.LESS_THAN_OR_EQUAL: "<=",
    Operator.GREATER_THAN: ">",
    Operator.GREATER_THAN_OR_EQUAL: ">=",
}


class _TemporaryTable:
    def __init__(self, connection: duckdb.DuckDBPyConnection, name: str) -> None:
        self._connection = connection
        self._name = name
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(Exception):
            self._connection.execute(f"DROP TABLE IF EXISTS {quote_ident(self._name)}")
        self._closed = True


class _ArrowTable:
    """Keep a reusable in-memory Arrow table alive for a DuckDB relation."""

    def __init__(self, table: pa.Table) -> None:
        self.table = table

    def close(self) -> None:
        self.table = None


class DuckDBExecutionEngine(ExecutionEngine):
    """An ExecutionEngine backed directly by the `duckdb` Python package.

    Unlike `SqlAlchemyExecutionEngine`, this engine does not go through SQLAlchemy at all:
    batches are `duckdb.DuckDBPyRelation` objects, and metrics are computed by building raw
    SQL expression strings that are executed via the relation's `.filter()`/`.aggregate()`
    API. This trades SQLAlchemy's automatic quoting/escaping for a dependency-light engine,
    so every SQL fragment built here or in a `_duckdb` metric partial must be constructed via
    `great_expectations.expectations.metrics.duckdb_sql_utils` rather than raw f-strings of
    user-controlled values (column names, `in_set` members, regex patterns, etc.).
    """

    def __init__(
        self,
        *args,
        connection_string: Optional[str] = None,
        arrow_replay_directory: str | Path | None = None,
        arrow_replay_strategy: Literal["memory", "ipc", "duckdb"] = "ipc",
        arrow_replay_max_arrow_bytes: int | None = None,
        arrow_replay_min_free_disk_bytes: int = 0,
        **kwargs,
    ) -> None:
        self._arrow_replay_directory = arrow_replay_directory
        self._arrow_replay_strategy = arrow_replay_strategy
        self._arrow_replay_limits = ArrowReplayLimits(
            max_arrow_bytes=arrow_replay_max_arrow_bytes,
            minimum_free_disk_bytes=arrow_replay_min_free_disk_bytes,
        )
        self._batch_resources: weakref.WeakSet[DuckDBBatchData] = weakref.WeakSet()
        self._last_metric_plan_diagnostics: MetricPlanDiagnostics | None = None
        self._closed = False
        self._connection: duckdb.DuckDBPyConnection = duckdb.connect(
            connection_string or ":memory:"
        )
        super().__init__(*args, **kwargs)

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._connection

    @property
    def last_metric_plan_diagnostics(self) -> MetricPlanDiagnostics | None:
        return self._last_metric_plan_diagnostics

    def close(self) -> None:
        if self._closed:
            return
        for batch_data in list(self._batch_resources):
            batch_data.close()
        self._connection.close()
        self._closed = True

    def evict_batch_data(self, batch_id: str) -> None:
        """Evict one cached batch and deterministically release its owned resources."""
        batch_data = self.batch_manager.remove_batch_data(batch_id)
        if isinstance(batch_data, DuckDBBatchData):
            batch_data.close()

    def _track_batch_data(self, batch_data: DuckDBBatchData) -> DuckDBBatchData:
        self._batch_resources.add(batch_data)
        return batch_data

    def _batch_data_from_runtime_data(self, batch_data: Any) -> DuckDBBatchData:
        stream = batch_data if isinstance(batch_data, ArrowQueryStream) else None
        reader = stream.reader if stream is not None else batch_data
        if pa and isinstance(reader, pa.RecordBatchReader):
            try:
                return self._batch_data_from_record_batch_reader(reader)
            finally:
                if stream is not None:
                    stream.close()
        return self._track_batch_data(
            DuckDBBatchData(self, self._relation_from_runtime_data(batch_data))
        )

    def _batch_data_from_record_batch_reader(self, reader: pa.RecordBatchReader) -> DuckDBBatchData:
        if self._arrow_replay_strategy == "memory":
            try:
                batches = list(self._iter_limited_batches(reader))
                table_resource = _ArrowTable(pa.Table.from_batches(batches, schema=reader.schema))
            finally:
                reader.close()
            relation = self.connection.from_arrow(table_resource.table)
            return self._track_batch_data(
                DuckDBBatchData(
                    self,
                    relation,
                    owned_resources=(table_resource,),
                    replay_diagnostics=ReplayDiagnostics(
                        strategy="memory",
                        rows=table_resource.table.num_rows,
                        record_batches=len(batches),
                        arrow_bytes=table_resource.table.nbytes,
                    ),
                )
            )

        if self._arrow_replay_strategy == "duckdb":
            counters = {"rows": 0, "record_batches": 0, "arrow_bytes": 0}
            try:
                bounded_reader = pa.RecordBatchReader.from_batches(
                    reader.schema,
                    self._iter_limited_batches(reader, counters=counters),
                )
                scan_relation = self.connection.from_arrow(bounded_reader)  # FIXME CoP
                table_name = f"_gx_batch_{uuid.uuid4().hex}"
                try:
                    materialize_sql = (
                        f"CREATE TEMP TABLE {quote_ident(table_name)} "
                        "AS SELECT * FROM scan_relation"
                    )
                    self.connection.execute(materialize_sql)
                except duckdb.InvalidInputException as error:
                    if "Arrow replay exceeded max_arrow_bytes" in str(error):
                        raise ArrowReplayLimitExceeded(  # FIXME CoP
                            str(error).split("Detail:", maxsplit=1)[0].strip()
                        ) from error
                    raise
            finally:
                if "bounded_reader" in locals():
                    bounded_reader.close()
                reader.close()
            return self._track_batch_data(
                DuckDBBatchData(
                    self,
                    self.connection.table(table_name),
                    owned_resources=(_TemporaryTable(self.connection, table_name),),
                    replay_diagnostics=ReplayDiagnostics(
                        strategy="duckdb",
                        rows=counters["rows"],
                        record_batches=counters["record_batches"],
                        arrow_bytes=counters["arrow_bytes"],
                    ),
                )
            )

        if self._arrow_replay_strategy == "ipc":
            replay = ArrowIPCReplay.from_reader(
                reader,
                directory=self._arrow_replay_directory,
                limits=self._arrow_replay_limits,
            )
            try:
                relation = replay.to_duckdb_relation(self.connection)
            except Exception:
                replay.close()
                raise
            return self._track_batch_data(
                DuckDBBatchData(
                    self,
                    relation,
                    owned_resources=(replay,),
                    replay_diagnostics=ReplayDiagnostics(
                        strategy="ipc",
                        rows=replay.stats.rows,
                        record_batches=replay.stats.record_batches,
                        arrow_bytes=replay.stats.arrow_bytes,
                        storage_bytes=replay.stats.file_bytes,
                        artifact_path=str(replay.path),
                    ),
                )
            )
        raise ValueError(  # noqa: TRY003 # FIXME CoP
            f"Unsupported Arrow replay strategy: {self._arrow_replay_strategy}"
        )

    def _iter_limited_batches(self, reader, *, counters: dict[str, int] | None = None):
        counters = (
            counters
            if counters is not None
            else {
                "rows": 0,
                "record_batches": 0,
                "arrow_bytes": 0,
            }
        )
        for batch in reader:
            next_arrow_bytes = counters["arrow_bytes"] + batch.nbytes
            limit = self._arrow_replay_limits.max_arrow_bytes
            if limit is not None and next_arrow_bytes > limit:
                raise ArrowReplayLimitExceeded(  # noqa: TRY003 # FIXME CoP
                    f"Arrow replay exceeded max_arrow_bytes ({next_arrow_bytes} > {limit})"
                )
            counters["rows"] += batch.num_rows
            counters["record_batches"] += 1
            counters["arrow_bytes"] = next_arrow_bytes
            yield batch

    def _relation_from_runtime_data(self, batch_data: Any) -> duckdb.DuckDBPyRelation:
        """Converts supported in-memory batch data into a DuckDB relation.

        A `pyarrow.RecordBatchReader` is first made replayable according to the
        configured memory, IPC, or DuckDB strategy because it is one-shot.
        `duckdb.DuckDBPyRelation` is returned as-is. `pyarrow.Table`,
        `pyarrow.RecordBatch`, and `polars.DataFrame` are handed to DuckDB's Arrow
        interop (`connection.from_arrow`), which scans the underlying Arrow buffers
        directly rather than copying through pandas. Only a `pandas.DataFrame` goes
        through `connection.from_df`, since that's the one format DuckDB can't scan
        zero-copy.
        """
        if isinstance(batch_data, duckdb.DuckDBPyRelation):
            return batch_data
        if pa and isinstance(batch_data, (pa.Table, pa.RecordBatch)):
            return self.connection.from_arrow(batch_data)
        if pl and isinstance(batch_data, pl.DataFrame):
            return self.connection.from_arrow(batch_data)
        if pd and isinstance(batch_data, pd.DataFrame):
            return self.connection.from_df(batch_data)
        raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
            "DuckDBExecutionEngine requires batch data that is a pandas DataFrame, a "
            "pyarrow.Table, a pyarrow.RecordBatch, a pyarrow.RecordBatchReader, a "
            "managed ArrowQueryStream, a "
            "polars.DataFrame, a "
            "duckdb.DuckDBPyRelation, or a "
            "DuckDBBatchData object."
        )

    @override
    def load_batch_data(self, batch_id: str, batch_data) -> None:
        if not isinstance(batch_data, DuckDBBatchData):
            batch_data = self._batch_data_from_runtime_data(batch_data)
        else:
            self._track_batch_data(batch_data)
        previous = self.batch_manager.batch_data_cache.get(batch_id)
        if isinstance(previous, DuckDBBatchData) and previous is not batch_data:
            previous.close()
        super().load_batch_data(batch_id=batch_id, batch_data=batch_data)

    def _batch_data_from_path_spec(self, batch_spec: PathBatchSpec) -> DuckDBBatchData:
        path = batch_spec.path
        reader_options = dict(batch_spec.reader_options or {})
        reader_method = batch_spec.reader_method
        if reader_method == "read_parquet" or str(path).lower().endswith((".parquet", ".pq")):
            scan_relation = self.connection.read_parquet(path, **reader_options)
        else:
            scan_relation = self.connection.read_csv(path, **reader_options)

        projection = batch_spec.get("projection")
        row_filter = batch_spec.get("row_filter")
        if projection:
            scan_relation = scan_relation.project(
                ", ".join(quote_ident(column) for column in projection)
            )
        if row_filter is not None:
            if not isinstance(row_filter, PredicateExpression):
                raise gx_exceptions.BatchSpecError(  # noqa: TRY003 # FIXME CoP
                    "PathBatchSpec row_filter must be a typed PredicateExpression."
                )
            scan_relation = scan_relation.filter(
                DuckDBMetricCompiler().compile_predicate(row_filter)
            )

        # Materialize once after projection/filter pushdown. Later metric queries
        # reuse the narrowed in-memory columnar table rather than rescanning the file.
        table_name = f"_gx_batch_{uuid.uuid4().hex}"
        self.connection.execute(
            f"CREATE TEMP TABLE {quote_ident(table_name)} AS SELECT * FROM scan_relation"
        )
        return self._track_batch_data(
            DuckDBBatchData(
                execution_engine=self,
                relation=self.connection.table(table_name),
                owned_resources=(_TemporaryTable(self.connection, table_name),),
            )
        )

    @override
    def get_batch_data_and_markers(
        self, batch_spec: BatchSpec
    ) -> Tuple[DuckDBBatchData, BatchMarkers]:
        batch_markers = BatchMarkers(
            {
                "ge_load_time": datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y%m%dT%H%M%S.%fZ"
                )
            }
        )

        if isinstance(batch_spec, RuntimeDataBatchSpec):
            batch_data = batch_spec.batch_data
            if isinstance(batch_data, str):
                raise gx_exceptions.ExecutionEngineError(  # noqa: TRY003 # FIXME CoP
                    f'DuckDBExecutionEngine has been passed a string type batch_data, "{batch_data}", '  # noqa: E501 # FIXME CoP
                    "which is illegal. Please check your config."
                )
            if isinstance(batch_data, DuckDBBatchData):
                typed_batch_data = self._track_batch_data(batch_data)
            else:
                try:
                    typed_batch_data = self._batch_data_from_runtime_data(batch_data)
                except gx_exceptions.GreatExpectationsError as e:
                    raise gx_exceptions.ExecutionEngineError(  # noqa: TRY003 # FIXME CoP
                        "RuntimeDataBatchSpec must provide a pandas DataFrame, pyarrow.Table, "
                        "pyarrow.RecordBatch, pyarrow.RecordBatchReader, polars.DataFrame, "
                        "managed ArrowQueryStream, "
                        "duckdb.DuckDBPyRelation, or "
                        "DuckDBBatchData object "
                        "for DuckDBExecutionEngine."
                    ) from e
            batch_spec.batch_data = "DuckDBRelation"
        elif isinstance(batch_spec, PathBatchSpec):
            typed_batch_data = self._batch_data_from_path_spec(batch_spec)
        else:
            raise gx_exceptions.BatchSpecError(  # noqa: TRY003 # FIXME CoP
                "batch_spec must be of type RuntimeDataBatchSpec or PathBatchSpec for "
                f"DuckDBExecutionEngine, not {batch_spec.__class__.__name__}"
            )

        return typed_batch_data, batch_markers

    @override
    def get_domain_records(self, domain_kwargs: dict) -> duckdb.DuckDBPyRelation:  # noqa: C901, PLR0912 # FIXME CoP
        batch_id: Optional[str] = domain_kwargs.get("batch_id")
        data_object: DuckDBBatchData
        if batch_id is None:
            if self.batch_manager.active_batch_data:
                data_object = cast("DuckDBBatchData", self.batch_manager.active_batch_data)
            else:
                raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                    "No batch is specified, but could not identify a loaded batch."
                )
        elif batch_id in self.batch_manager.batch_data_cache:
            data_object = cast("DuckDBBatchData", self.batch_manager.batch_data_cache[batch_id])
        else:
            raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                f"Unable to find batch with batch_id {batch_id}"
            )

        relation: duckdb.DuckDBPyRelation = data_object.relation

        row_condition = domain_kwargs.get("row_condition")
        if row_condition is not None:
            if isinstance(row_condition, dict):
                row_condition = deserialize_row_condition(row_condition)

            if isinstance(row_condition, PassThroughCondition):
                raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                    "PassThroughCondition (pandas/spark syntax) is not supported for "
                    "DuckDBExecutionEngine. Please use the latest documented row_condition "
                    "syntax, which does not require condition_parser."
                )
            if not isinstance(row_condition, Condition):
                raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                    "DuckDBExecutionEngine only supports the structured row_condition syntax."
                )

            relation = relation.filter(self.condition_to_filter_clause(row_condition))

        if "column" in domain_kwargs:
            return relation

        if (
            "column_A" in domain_kwargs
            and "column_B" in domain_kwargs
            and "ignore_row_if" in domain_kwargs
        ):
            column_a = quote_ident(domain_kwargs["column_A"])
            column_b = quote_ident(domain_kwargs["column_B"])
            ignore_row_if = domain_kwargs["ignore_row_if"]
            if ignore_row_if == "both_values_are_missing":
                relation = relation.filter(f"NOT ({column_a} IS NULL AND {column_b} IS NULL)")
            elif ignore_row_if == "either_value_is_missing":
                relation = relation.filter(f"NOT ({column_a} IS NULL OR {column_b} IS NULL)")
            elif ignore_row_if != "neither":
                raise ValueError(f'Unrecognized value of ignore_row_if ("{ignore_row_if}").')  # noqa: TRY003 # FIXME CoP
            return relation

        if "column_list" in domain_kwargs and "ignore_row_if" in domain_kwargs:
            column_list = [quote_ident(name) for name in domain_kwargs["column_list"]]
            ignore_row_if = domain_kwargs["ignore_row_if"]
            if ignore_row_if == "all_values_are_missing":
                all_null = " AND ".join(f"{col} IS NULL" for col in column_list)
                relation = relation.filter(f"NOT ({all_null})")
            elif ignore_row_if == "any_value_is_missing":
                any_null = " OR ".join(f"{col} IS NULL" for col in column_list)
                relation = relation.filter(f"NOT ({any_null})")
            elif ignore_row_if != "never":
                raise ValueError(f'Unrecognized value of ignore_row_if ("{ignore_row_if}").')  # noqa: TRY003 # FIXME CoP
            return relation

        return relation

    @override
    def get_compute_domain(
        self,
        domain_kwargs: dict,
        domain_type,
        accessor_keys=None,
    ) -> Tuple[Any, dict, dict]:
        partitioned_domain_kwargs = self._partition_domain_kwargs(
            domain_kwargs, domain_type, accessor_keys
        )
        relation = self.get_domain_records(domain_kwargs=domain_kwargs)
        return (
            relation,
            partitioned_domain_kwargs.compute,
            partitioned_domain_kwargs.accessor,
        )

    @override
    def resolve_metric_bundle(
        self,
        metric_fn_bundle,
    ) -> dict[MetricConfigurationID, MetricValue]:
        typed_computations = []
        legacy_computations = []
        for computation in metric_fn_bundle:
            if isinstance(computation.metric_fn, MetricExpression):
                typed_computations.append(computation)
            else:
                legacy_computations.append(computation)

        resolved_metrics: dict[MetricConfigurationID, MetricValue] = {}
        if typed_computations:
            validation_plan = ValidationPlan.from_computations(typed_computations)
            execution_plan = MetricExecutionPlan.from_validation_plan(validation_plan)
            resolved_metrics.update(self._resolve_metric_execution_plan(execution_plan))
        if legacy_computations:
            resolved_metrics.update(self._resolve_legacy_metric_bundle(legacy_computations))
        return resolved_metrics

    def _resolve_metric_execution_plan(
        self,
        plan: MetricExecutionPlan,
    ) -> dict[MetricConfigurationID, MetricValue]:
        self._last_metric_plan_diagnostics = plan.diagnostics
        compiler = DuckDBMetricCompiler()
        resolved_metrics: dict[MetricConfigurationID, MetricValue] = {}

        for query in plan.queries:
            relation = self.get_domain_records(domain_kwargs=query.domain.kwargs)
            aggregate_sql = ", ".join(
                f"({compiler.compile(metric.expression)}) AS {metric.alias}"
                for metric in query.metrics
            )
            try:
                row = relation.aggregate(aggregate_sql).fetchone()
            except Exception as e:
                raise gx_exceptions.ExecutionEngineError(  # FIXME CoP
                    message=f"Error while executing typed DuckDB metric plan: {e!s}"
                ) from e

            if row is None:
                raise gx_exceptions.ExecutionEngineError(  # FIXME CoP
                    message="Typed DuckDB metric plan unexpectedly returned no rows."
                )

            for idx, metric in enumerate(query.metrics):
                resolved_metrics[metric.metric_id] = convert_to_json_serializable(data=row[idx])

        return resolved_metrics

    def _resolve_legacy_metric_bundle(
        self,
        metric_fn_bundle,
    ) -> dict[MetricConfigurationID, MetricValue]:
        """Resolve raw SQL metric fragments while providers migrate to typed expressions."""
        resolved_metrics: dict[MetricConfigurationID, MetricValue] = {}

        domain_groups: dict[Any, dict] = {}
        bundled_metric_configuration: MetricComputationConfiguration
        for bundled_metric_configuration in metric_fn_bundle:
            domain_kwargs = bundled_metric_configuration.compute_domain_kwargs or {}
            if not isinstance(domain_kwargs, IDDict):
                domain_kwargs = IDDict(domain_kwargs)
            domain_id = domain_kwargs.to_id()

            group = domain_groups.setdefault(
                domain_id, {"domain_kwargs": domain_kwargs, "exprs": []}
            )
            alias = f"m{len(group['exprs'])}"
            group["exprs"].append(
                (bundled_metric_configuration.metric_fn, alias, bundled_metric_configuration)
            )

        for group in domain_groups.values():
            relation = self.get_domain_records(domain_kwargs=group["domain_kwargs"])
            aggregate_expr = ", ".join(f"({expr}) AS {alias}" for expr, alias, _ in group["exprs"])

            try:
                result_relation = relation.aggregate(aggregate_expr)
                row = result_relation.fetchone()
            except Exception as e:
                raise gx_exceptions.ExecutionEngineError(  # FIXME CoP
                    message=f"Error while executing DuckDB aggregate query: {e!s}"
                ) from e

            if row is None:
                raise gx_exceptions.ExecutionEngineError(  # FIXME CoP
                    message="DuckDB aggregate query unexpectedly returned no rows."
                )

            for idx, (_, _, bundled_metric_configuration) in enumerate(group["exprs"]):
                metric_id = bundled_metric_configuration.metric_configuration.id
                resolved_metrics[metric_id] = convert_to_json_serializable(data=row[idx])

        return resolved_metrics

    @override
    def condition_to_filter_clause(self, condition: Condition) -> str:
        output = super().condition_to_filter_clause(condition)
        if not isinstance(output, str):
            raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                f"Expected a SQL filter clause string, but got {output!r}"
            )
        return output

    @override
    def _comparison_condition_to_filter_clause(self, condition: ComparisonCondition) -> str:
        col = quote_ident(condition.column.name)
        op = condition.operator
        if op == Operator.IN:
            return f"{col} IN {sql_literal_list(condition.parameter)}"
        if op == Operator.NOT_IN:
            return f"{col} NOT IN {sql_literal_list(condition.parameter)}"

        sql_op = _COMPARISON_OPERATOR_TO_SQL.get(op)
        if sql_op is None:
            raise gx_exceptions.GreatExpectationsError(  # noqa: TRY003 # FIXME CoP
                f"Unsupported operator for DuckDBExecutionEngine: {op}"
            )
        return f"{col} {sql_op} {sql_literal(condition.parameter)}"

    @override
    def _nullity_condition_to_filter_clause(self, condition: NullityCondition) -> str:
        col = quote_ident(condition.column.name)
        return f"{col} IS NULL" if condition.is_null else f"{col} IS NOT NULL"

    @override
    def _and_condition_to_filter_clause(self, condition: AndCondition) -> str:
        clauses = [self.condition_to_filter_clause(c) for c in condition.conditions]
        return "(" + " AND ".join(clauses) + ")"

    @override
    def _or_condition_to_filter_clause(self, condition: OrCondition) -> str:
        clauses = [self.condition_to_filter_clause(c) for c in condition.conditions]
        return "(" + " OR ".join(clauses) + ")"
