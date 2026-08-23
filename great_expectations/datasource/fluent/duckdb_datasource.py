from __future__ import annotations

from pprint import pformat as pf
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Literal, Optional, Type

import great_expectations.exceptions as gx_exceptions
from great_expectations._docs_decorators import public_api
from great_expectations.compatibility import pydantic
from great_expectations.compatibility.duckdb import duckdb
from great_expectations.compatibility.pandas import pandas as pd
from great_expectations.compatibility.polars import polars as pl
from great_expectations.compatibility.pyarrow import pyarrow as pa
from great_expectations.compatibility.typing_extensions import override
from great_expectations.core.batch import LegacyBatchDefinition
from great_expectations.core.batch_spec import PathBatchSpec, RuntimeDataBatchSpec
from great_expectations.core.id_dict import IDDict
from great_expectations.datasource.fluent import BatchParameters, BatchRequest
from great_expectations.datasource.fluent.batch_identifier_util import make_batch_identifier
from great_expectations.datasource.fluent.constants import _DATA_CONNECTOR_NAME
from great_expectations.datasource.fluent.interfaces import Batch, DataAsset, Datasource
from great_expectations.exceptions.exceptions import BuildBatchRequestError
from great_expectations.execution_engine.arrow_batch_source import (
    ExtractionRequest,
    SourceCapabilities,
)
from great_expectations.execution_engine.duckdb_execution_engine import DuckDBExecutionEngine
from great_expectations.execution_engine.duckdb_metric_compiler import DuckDBMetricCompiler
from great_expectations.execution_engine.metric_execution_plan import PredicateExpression

if TYPE_CHECKING:
    from great_expectations.core.partitioners import ColumnPartitioner
    from great_expectations.datasource.fluent.data_connector.batch_filter import BatchSlice
    from great_expectations.datasource.fluent.interfaces import BatchMetadata


def _is_in_memory_data(value: Any) -> bool:
    """True for the in-memory, columnar objects DuckDB can scan without a pandas
    round-trip: a duckdb.DuckDBPyRelation directly, or anything DuckDB reads via Arrow
    (pyarrow.Table, pyarrow.RecordBatch, polars.DataFrame). A pandas.DataFrame is also
    accepted, for parity with other datasources, though DuckDB has to materialize that
    one via `from_df`.
    """
    return (
        (bool(duckdb) and isinstance(value, duckdb.DuckDBPyRelation))
        or (bool(pa) and isinstance(value, (pa.Table, pa.RecordBatch, pa.RecordBatchReader)))
        or (bool(pl) and isinstance(value, pl.DataFrame))
        or (bool(pd) and isinstance(value, pd.DataFrame))
    )


@public_api
class _DuckDBDataAsset(DataAsset):
    """A DuckDB DataAsset is a whole-file DataAsset: each Batch is the entire file."""

    pushdown_capabilities: ClassVar[SourceCapabilities] = SourceCapabilities(
        projection=True,
        filtering=True,
    )

    @override
    def test_connection(self) -> None: ...

    @override
    def get_batch_parameters_keys(
        self, partitioner: Optional[ColumnPartitioner] = None
    ) -> tuple[str, ...]:
        return ("columns", "row_filter")

    @staticmethod
    def _extraction_from_options(options: BatchParameters | None) -> ExtractionRequest:
        options = options or {}
        columns = options.get("columns", ())
        row_filter = options.get("row_filter")
        if not isinstance(columns, (list, tuple)) or not all(
            isinstance(column, str) for column in columns
        ):
            raise BuildBatchRequestError(message="'columns' must be a list or tuple of strings.")
        if row_filter is not None and not isinstance(row_filter, PredicateExpression):
            raise BuildBatchRequestError(
                message="'row_filter' must be a typed PredicateExpression."
            )
        return ExtractionRequest(columns=tuple(columns), predicate=row_filter)

    @override
    def get_batch_identifiers_list(self, batch_request: BatchRequest) -> List[dict]:
        return [IDDict(self._metadata_options(batch_request.options))]

    @staticmethod
    def _metadata_options(options: BatchParameters) -> dict:
        metadata_options = dict(options)
        row_filter = metadata_options.get("row_filter")
        if isinstance(row_filter, PredicateExpression):
            metadata_options["row_filter"] = DuckDBMetricCompiler().compile_predicate(row_filter)
        return metadata_options

    @override
    def build_batch_request(
        self,
        options: Optional[BatchParameters] = None,
        batch_slice: Optional[BatchSlice] = None,
        partitioner: Optional[ColumnPartitioner] = None,
    ) -> BatchRequest:
        """A batch request that can be used to obtain batches for this DataAsset.

        Args:
            options: Optional source projection and filter. ``columns`` is a list of
                column names and ``row_filter`` is a typed PredicateExpression.
            batch_slice: This is not currently supported and must be None for this data asset.
            partitioner: This is not currently supported and must be None for this data asset.

        Returns:
            A BatchRequest object that can be used to obtain a batch from an Asset by calling
            the get_batch method.
        """
        options = options or {}
        unsupported_options = set(options) - {"columns", "row_filter"}
        if unsupported_options:
            raise BuildBatchRequestError(
                message=f"Unsupported batch options: {sorted(unsupported_options)}."
            )
        extraction = self._extraction_from_options(options)
        self.pushdown_capabilities.require(extraction)
        if batch_slice is not None:
            raise BuildBatchRequestError(
                message="batch_slice is not currently supported for this DataAsset "
                "and must be None."
            )
        if partitioner is not None:
            raise BuildBatchRequestError(
                message="partitioner is not currently supported for this DataAsset "
                "and must be None."
            )

        return BatchRequest(
            datasource_name=self.datasource.name,
            data_asset_name=self.name,
            options=options,
        )

    @override
    def _validate_batch_request(self, batch_request: BatchRequest) -> None:
        if not (
            batch_request.datasource_name == self.datasource.name
            and batch_request.data_asset_name == self.name
            and not (set(batch_request.options) - {"columns", "row_filter"})
        ):
            expect_batch_request_form = BatchRequest(
                datasource_name=self.datasource.name,
                data_asset_name=self.name,
                options={},
            )
            raise BuildBatchRequestError(
                message="BatchRequest should have form:\n"
                f"{pf(expect_batch_request_form.dict())}\n"
                f"but actually has form:\n{pf(batch_request.dict())}\n"
            )
        extraction = self._extraction_from_options(batch_request.options)
        self.pushdown_capabilities.require(extraction)

    def _build_batch_spec(self, extraction: ExtractionRequest) -> PathBatchSpec:
        raise NotImplementedError

    @override
    def get_batch(self, batch_request: BatchRequest) -> Batch:
        self._validate_batch_request(batch_request)

        extraction = self._extraction_from_options(batch_request.options)
        batch_spec = self._build_batch_spec(extraction)
        execution_engine: DuckDBExecutionEngine = self.datasource.get_execution_engine()
        data, markers = execution_engine.get_batch_data_and_markers(batch_spec=batch_spec)
        if extraction.predicate is not None:
            batch_spec["row_filter"] = DuckDBMetricCompiler().compile_predicate(
                extraction.predicate
            )

        batch_definition = LegacyBatchDefinition(
            datasource_name=self.datasource.name,
            data_connector_name=_DATA_CONNECTOR_NAME,
            data_asset_name=self.name,
            batch_identifiers=IDDict(self._metadata_options(batch_request.options)),
            batch_spec_passthrough=None,
        )

        batch_metadata: BatchMetadata = self._get_batch_metadata_from_batch_request(
            batch_request=batch_request
        )

        return Batch(
            datasource=self.datasource,
            data_asset=self,
            batch_request=batch_request,
            data=data,
            metadata=batch_metadata,
            batch_markers=markers,
            batch_spec=batch_spec,
            batch_definition=batch_definition,
        )


class DataFrameAsset(_DuckDBDataAsset):
    """A DuckDB DataAsset backed by data already in memory.

    Accepts a pandas.DataFrame, pyarrow.Table, pyarrow.RecordBatch, polars.DataFrame,
    or duckdb.DuckDBPyRelation. Arrow Tables and RecordBatches retain their buffers;
    Polars and DuckDB relations also use DuckDB's native interop without a pandas
    round-trip.
    """

    type: Literal["dataframe"] = "dataframe"

    class Config:
        extra = pydantic.Extra.forbid

    @override
    def get_batch_parameters_keys(
        self, partitioner: Optional[ColumnPartitioner] = None
    ) -> tuple[str, ...]:
        return ("dataframe",)

    @override
    def build_batch_request(
        self,
        options: Optional[BatchParameters] = None,
        batch_slice: Optional[BatchSlice] = None,
        partitioner: Optional[ColumnPartitioner] = None,
    ) -> BatchRequest:
        """A batch request that can be used to obtain batches for this DataAsset.

        Args:
            options: This should have 1 key, 'dataframe', whose value is the in-memory
                data to validate (a pandas.DataFrame, pyarrow.Table, pyarrow.RecordBatch,
                pyarrow.RecordBatchReader, polars.DataFrame, or duckdb.DuckDBPyRelation).
            batch_slice: This is not currently supported and must be None for this data asset.
            partitioner: This is not currently supported and must be None for this data asset.

        Returns:
            A BatchRequest object that can be used to obtain a batch from an Asset by calling
            the get_batch method.
        """
        if batch_slice is not None:
            raise BuildBatchRequestError(
                message="batch_slice is not currently supported for this DataAsset "
                "and must be None."
            )

        if partitioner is not None:
            raise BuildBatchRequestError(
                message="partitioner is not currently supported for this DataAsset "
                "and must be None."
            )

        if not (options is not None and "dataframe" in options and len(options) == 1):
            raise BuildBatchRequestError(message="options must contain exactly 1 key, 'dataframe'.")

        if not _is_in_memory_data(options["dataframe"]):
            raise BuildBatchRequestError(
                message="Cannot build batch request for dataframe asset without a pandas "
                "DataFrame, pyarrow.Table, pyarrow.RecordBatch, pyarrow.RecordBatchReader, "
                "polars.DataFrame, or "
                "duckdb.DuckDBPyRelation"
            )

        return BatchRequest(
            datasource_name=self.datasource.name,
            data_asset_name=self.name,
            options=options,
        )

    @override
    def _validate_batch_request(self, batch_request: BatchRequest) -> None:
        if not (
            batch_request.datasource_name == self.datasource.name
            and batch_request.data_asset_name == self.name
            and batch_request.options
            and len(batch_request.options) == 1
            and "dataframe" in batch_request.options
            and _is_in_memory_data(batch_request.options["dataframe"])
        ):
            raise gx_exceptions.InvalidBatchRequestError(  # noqa: TRY003 # FIXME CoP
                "BatchRequest for a DuckDB DataFrameAsset must have a 'dataframe' option "
                "whose value is a pandas.DataFrame, pyarrow.Table, pyarrow.RecordBatch, "
                "pyarrow.RecordBatchReader, polars.DataFrame, or "
                f"duckdb.DuckDBPyRelation, but got:\n"
                f"{pf(batch_request.dict())}\n"
            )

    @override
    def get_batch_identifiers_list(self, batch_request: BatchRequest) -> List[dict]:
        return [IDDict(batch_request.options)]

    @override
    def get_batch(self, batch_request: BatchRequest) -> Batch:
        self._validate_batch_request(batch_request)

        batch_spec = RuntimeDataBatchSpec(batch_data=batch_request.options["dataframe"])
        execution_engine: DuckDBExecutionEngine = self.datasource.get_execution_engine()
        data, markers = execution_engine.get_batch_data_and_markers(batch_spec=batch_spec)

        batch_definition = LegacyBatchDefinition(
            datasource_name=self.datasource.name,
            data_connector_name=_DATA_CONNECTOR_NAME,
            data_asset_name=self.name,
            batch_identifiers=make_batch_identifier(batch_request.options),
            batch_spec_passthrough=None,
        )

        batch_metadata: BatchMetadata = self._get_batch_metadata_from_batch_request(
            batch_request=batch_request, ignore_options=("dataframe",)
        )

        return Batch(
            datasource=self.datasource,
            data_asset=self,
            batch_request=batch_request,
            data=data,
            metadata=batch_metadata,
            batch_markers=markers,
            batch_spec=batch_spec,
            batch_definition=batch_definition,
        )


class CSVAsset(_DuckDBDataAsset):
    type: Literal["csv"] = "csv"
    path: str
    reader_options: Dict = pydantic.Field(default_factory=dict)

    @override
    def _build_batch_spec(self, extraction: ExtractionRequest) -> PathBatchSpec:
        return PathBatchSpec(
            path=self.path,
            reader_method="read_csv",
            reader_options=dict(self.reader_options),
            projection=extraction.columns,
            row_filter=extraction.predicate,
        )


class ParquetAsset(_DuckDBDataAsset):
    type: Literal["parquet"] = "parquet"
    path: str
    reader_options: Dict = pydantic.Field(default_factory=dict)

    @override
    def _build_batch_spec(self, extraction: ExtractionRequest) -> PathBatchSpec:
        return PathBatchSpec(
            path=self.path,
            reader_method="read_parquet",
            reader_options=dict(self.reader_options),
            projection=extraction.columns,
            row_filter=extraction.predicate,
        )


@public_api
class DuckDBDatasource(Datasource):
    """Adds a DuckDB datasource to the data context, backed directly by the `duckdb`
    package rather than a SQLAlchemy dialect.

    Args:
        name: The name of this DuckDB datasource.
        assets: An optional dictionary whose keys are DataAsset names and whose values are
            DataAsset objects.
    """

    asset_types: ClassVar[List[Type[DataAsset]]] = [CSVAsset, ParquetAsset, DataFrameAsset]

    type: Literal["duckdb"] = "duckdb"
    assets: List[CSVAsset | ParquetAsset | DataFrameAsset] = []

    @property
    @override
    def execution_engine_type(self) -> Type[DuckDBExecutionEngine]:
        return DuckDBExecutionEngine

    @override
    def test_connection(self, test_assets: bool = True) -> None:
        pass

    @public_api
    def add_csv_asset(
        self,
        name: str,
        path: str,
        reader_options: Optional[Dict] = None,
        batch_metadata: Optional[BatchMetadata] = None,
    ) -> CSVAsset:
        """Adds a CSV asset, read directly by DuckDB via `read_csv`, to this datasource.

        Args:
            name: The name of this asset.
            path: The path to the CSV file to read.
            reader_options: Additional keyword arguments passed through to DuckDB's `read_csv`.
            batch_metadata: An arbitrary dictionary for a caller to annotate the asset.

        Returns:
            The CSVAsset added.
        """
        asset = CSVAsset(
            name=name,
            path=path,
            reader_options=reader_options or {},
            batch_metadata=batch_metadata or {},
        )
        return self._add_asset(asset)

    @public_api
    def add_parquet_asset(
        self,
        name: str,
        path: str,
        reader_options: Optional[Dict] = None,
        batch_metadata: Optional[BatchMetadata] = None,
    ) -> ParquetAsset:
        """Adds a Parquet asset, read directly by DuckDB via `read_parquet`, to this datasource.

        Args:
            name: The name of this asset.
            path: The path to the Parquet file to read.
            reader_options: Additional keyword arguments passed through to DuckDB's `read_parquet`.
            batch_metadata: An arbitrary dictionary for a caller to annotate the asset.

        Returns:
            The ParquetAsset added.
        """
        asset = ParquetAsset(
            name=name,
            path=path,
            reader_options=reader_options or {},
            batch_metadata=batch_metadata or {},
        )
        return self._add_asset(asset)

    @public_api
    def add_dataframe_asset(
        self,
        name: str,
        batch_metadata: Optional[BatchMetadata] = None,
    ) -> DataFrameAsset:
        """Adds a DataFrame asset to this datasource, for validating data already in memory.

        DuckDB scans a pyarrow.Table or pyarrow.RecordBatch while retaining its Arrow
        buffers. Polars DataFrames and DuckDB relations also use native DuckDB interop
        without a pandas round-trip. A pandas.DataFrame is accepted for parity with
        other datasources.

        Args:
            name: The name of this asset.
            batch_metadata: An arbitrary dictionary for a caller to annotate the asset.

        Returns:
            The DataFrameAsset added.
        """
        asset = DataFrameAsset(
            name=name,
            batch_metadata=batch_metadata or {},
        )
        return self._add_asset(asset)
