from __future__ import annotations

import contextlib
from pprint import pformat as pf
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Literal, Optional, Type, cast

import great_expectations.exceptions as gx_exceptions
from great_expectations._docs_decorators import public_api
from great_expectations.compatibility import pydantic
from great_expectations.compatibility.typing_extensions import override
from great_expectations.core.batch import LegacyBatchDefinition
from great_expectations.core.batch_spec import RuntimeDataBatchSpec
from great_expectations.core.id_dict import IDDict
from great_expectations.datasource.fluent.batch_request import BatchParameters, BatchRequest
from great_expectations.datasource.fluent.config_str import ConfigStr
from great_expectations.datasource.fluent.constants import (
    _DATA_CONNECTOR_NAME,
    SNOWFLAKE_PARTNER_APPLICATION_CLOUD,
    SNOWFLAKE_PARTNER_APPLICATION_OSS,
)
from great_expectations.datasource.fluent.interfaces import (
    Batch,
    DataAsset,
    Datasource,
    TestConnectionError,
)
from great_expectations.exceptions.exceptions import BuildBatchRequestError
from great_expectations.execution_engine.arrow_batch_source import (
    ExtractionRequest,
    SourceCapabilities,
)
from great_expectations.execution_engine.duckdb_execution_engine import DuckDBExecutionEngine
from great_expectations.execution_engine.metric_execution_plan import PredicateExpression
from great_expectations.execution_engine.snowflake_adbc import (
    SnowflakeADBCArrowBatchSource,
    SnowflakeADBCConfig,
)
from great_expectations.execution_engine.snowflake_metric_compiler import (
    SnowflakeMetricCompiler,
)

if TYPE_CHECKING:
    from great_expectations.core.partitioners import ColumnPartitioner
    from great_expectations.datasource.fluent.data_connector.batch_filter import BatchSlice
    from great_expectations.datasource.fluent.interfaces import BatchMetadata


def _quote_snowflake_identifier(identifier: str) -> str:
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


class _SnowflakeADBCAsset(DataAsset):
    pushdown_capabilities: ClassVar[SourceCapabilities] = SourceCapabilities(
        projection=True,
        filtering=True,
    )

    @property
    def _snowflake_adbc_datasource(self) -> SnowflakeADBCDatasource:
        return cast("SnowflakeADBCDatasource", self.datasource)

    def _query(
        self,
        *,
        extraction: ExtractionRequest | None = None,
        limit: int | None = None,
    ) -> str:
        raise NotImplementedError

    @staticmethod
    def _extraction_from_options(options: BatchParameters | None) -> ExtractionRequest:
        options = options or {}
        columns = options.get("columns") or ()
        predicate = options.get("row_filter")
        if not isinstance(columns, (list, tuple)) or any(
            not isinstance(column, str) for column in columns
        ):
            raise BuildBatchRequestError(message="columns must be a list or tuple of names.")
        if predicate is not None and not isinstance(predicate, PredicateExpression):
            raise BuildBatchRequestError(message="row_filter must be a typed PredicateExpression.")
        return ExtractionRequest(columns=tuple(columns), predicate=predicate)

    @override
    def test_connection(self) -> None:
        try:
            stream = self._snowflake_adbc_datasource.get_arrow_source().execute(
                self._query(limit=1),
                query_tag=f"gx_test_asset_{self.name}",
            )
            with stream:
                next(iter(stream), None)
        except Exception as error:
            raise TestConnectionError(  # noqa: TRY003 # FIXME CoP
                f'Attempt to connect to asset "{self.name}" failed', cause=error
            ) from error

    @override
    def get_batch_parameters_keys(
        self, partitioner: Optional[ColumnPartitioner] = None
    ) -> tuple[str, ...]:
        return ("columns", "row_filter")

    @override
    def get_batch_identifiers_list(self, batch_request: BatchRequest) -> List[dict]:
        return [IDDict(self._metadata_options(batch_request.options))]

    @staticmethod
    def _metadata_options(options: BatchParameters) -> dict:
        metadata_options = dict(options)
        row_filter = metadata_options.get("row_filter")
        if isinstance(row_filter, PredicateExpression):
            metadata_options["row_filter"] = SnowflakeMetricCompiler().compile_predicate(row_filter)
        return metadata_options

    @override
    def build_batch_request(
        self,
        options: Optional[BatchParameters] = None,
        batch_slice: Optional[BatchSlice] = None,
        partitioner: Optional[ColumnPartitioner] = None,
    ) -> BatchRequest:
        unknown_options = set(options or {}) - set(self.get_batch_parameters_keys())
        if unknown_options:
            raise BuildBatchRequestError(
                message=f"unsupported batch options: {sorted(unknown_options)}"
            )
        self._extraction_from_options(options)
        if batch_slice is not None:
            raise BuildBatchRequestError(
                message="batch_slice is not currently supported and must be None."
            )
        if partitioner is not None:
            raise BuildBatchRequestError(
                message="partitioner is not currently supported and must be None."
            )
        return BatchRequest(
            datasource_name=self.datasource.name,
            data_asset_name=self.name,
            options=options or {},
        )

    @override
    def _validate_batch_request(self, batch_request: BatchRequest) -> None:
        if not (
            batch_request.datasource_name == self.datasource.name
            and batch_request.data_asset_name == self.name
        ):
            expected = BatchRequest(
                datasource_name=self.datasource.name,
                data_asset_name=self.name,
                options={},
            )
            raise gx_exceptions.InvalidBatchRequestError(  # noqa: TRY003 # FIXME CoP
                "BatchRequest should have form:\n"
                f"{pf(expected.dict())}\n"
                f"but actually has form:\n{pf(batch_request.dict())}\n"
            )
        self._extraction_from_options(batch_request.options)

    @override
    def get_batch(self, batch_request: BatchRequest) -> Batch:
        self._validate_batch_request(batch_request)
        datasource = self._snowflake_adbc_datasource
        extraction = self._extraction_from_options(batch_request.options)
        self.pushdown_capabilities.require(extraction)
        stream = datasource.get_arrow_source().execute(
            self._query(extraction=extraction),
            query_tag=f"gx_validation_{datasource.name}_{self.name}",
        )
        batch_spec = RuntimeDataBatchSpec(batch_data=stream)
        data, markers = datasource.get_execution_engine().get_batch_data_and_markers(
            batch_spec=batch_spec
        )

        batch_definition = LegacyBatchDefinition(
            datasource_name=datasource.name,
            data_connector_name=_DATA_CONNECTOR_NAME,
            data_asset_name=self.name,
            batch_identifiers=IDDict(self._metadata_options(batch_request.options)),
            batch_spec_passthrough=None,
        )
        batch_metadata: BatchMetadata = self._get_batch_metadata_from_batch_request(
            batch_request=batch_request
        )
        return Batch(
            datasource=datasource,
            data_asset=self,
            batch_request=batch_request,
            data=data,
            metadata=batch_metadata,
            batch_markers=markers,
            batch_spec=batch_spec,
            batch_definition=batch_definition,
        )


class SnowflakeADBCTableAsset(_SnowflakeADBCAsset):
    type: Literal["table"] = "table"
    table_name: str
    database: Optional[str] = None
    schema_: Optional[str] = pydantic.Field(None, alias="schema")

    @override
    def _query(
        self,
        *,
        extraction: ExtractionRequest | None = None,
        limit: int | None = None,
    ) -> str:
        datasource = self._snowflake_adbc_datasource
        parts = (
            self.database or str(datasource.database),
            self.schema_ or str(datasource.schema_),
            self.table_name,
        )
        qualified_name = ".".join(_quote_snowflake_identifier(part) for part in parts)
        extraction = extraction or ExtractionRequest(limit=limit)
        projection = (
            ", ".join(_quote_snowflake_identifier(column) for column in extraction.columns)
            if extraction.columns
            else "*"
        )
        where_clause = ""
        if extraction.predicate is not None:
            where_clause = " WHERE " + SnowflakeMetricCompiler().compile_predicate(
                extraction.predicate
            )
        effective_limit = extraction.limit if extraction.limit is not None else limit
        limit_clause = f" LIMIT {effective_limit}" if effective_limit is not None else ""
        return f"SELECT {projection} FROM {qualified_name}{where_clause}{limit_clause}"


class SnowflakeADBCQueryAsset(_SnowflakeADBCAsset):
    type: Literal["query"] = "query"
    query: str

    @pydantic.validator("query")
    def _query_must_be_select(cls, value: str) -> str:
        if not value.lstrip().lower().startswith(("select", "with")):
            raise ValueError("query must begin with SELECT or WITH")  # noqa: TRY003 # FIXME CoP
        return value

    @override
    def _query(
        self,
        *,
        extraction: ExtractionRequest | None = None,
        limit: int | None = None,
    ) -> str:
        extraction = extraction or ExtractionRequest(limit=limit)
        if not extraction.columns and extraction.predicate is None and extraction.limit is None:
            return self.query
        projection = (
            ", ".join(_quote_snowflake_identifier(column) for column in extraction.columns)
            if extraction.columns
            else "*"
        )
        where_clause = ""
        if extraction.predicate is not None:
            where_clause = " WHERE " + SnowflakeMetricCompiler().compile_predicate(
                extraction.predicate
            )
        effective_limit = extraction.limit if extraction.limit is not None else limit
        limit_clause = f" LIMIT {effective_limit}" if effective_limit is not None else ""
        query = self.query.rstrip().rstrip(";")
        return f"SELECT {projection} FROM ({query}) AS gx_asset{where_clause}{limit_clause}"


@public_api
class SnowflakeADBCDatasource(Datasource):
    """Extract Snowflake Arrow batches through ADBC and validate them with DuckDB."""

    asset_types: ClassVar[List[Type[DataAsset]]] = [
        SnowflakeADBCTableAsset,
        SnowflakeADBCQueryAsset,
    ]
    _EXTRA_EXCLUDED_EXEC_ENG_ARGS: ClassVar[set[str]] = {
        "account",
        "user",
        "auth_type",
        "password",
        "private_key",
        "private_key_path",
        "private_key_passphrase",
        "database",
        "schema_",
        "warehouse",
        "role",
        "adbc_driver",
        "adbc_options",
        "result_queue_size",
        "prefetch_concurrency",
        "duckdb_connection_string",
        "arrow_replay_strategy",
        "arrow_replay_directory",
        "arrow_replay_max_arrow_bytes",
        "arrow_replay_min_free_disk_bytes",
    }

    type: Literal["snowflake_adbc"] = "snowflake_adbc"
    account: ConfigStr | str
    user: ConfigStr | str
    database: ConfigStr | str
    schema_: ConfigStr | str = pydantic.Field(alias="schema")
    warehouse: ConfigStr | str
    role: ConfigStr | str
    auth_type: Literal["external_browser", "key_pair", "password"] = "key_pair"
    password: ConfigStr | str | None = None
    private_key: ConfigStr | str | None = None
    private_key_path: ConfigStr | str | None = None
    private_key_passphrase: ConfigStr | str | None = None
    adbc_driver: ConfigStr | str = "snowflake"
    adbc_options: Dict[str, Any] = pydantic.Field(default_factory=dict)
    result_queue_size: pydantic.PositiveInt = 8
    prefetch_concurrency: pydantic.PositiveInt = 2
    duckdb_connection_string: ConfigStr | str | None = None
    arrow_replay_strategy: Literal["memory", "ipc", "duckdb"] = "ipc"
    arrow_replay_directory: ConfigStr | str | None = None
    arrow_replay_max_arrow_bytes: pydantic.PositiveInt | None = None
    arrow_replay_min_free_disk_bytes: pydantic.NonNegativeInt = 0
    assets: List[SnowflakeADBCTableAsset | SnowflakeADBCQueryAsset] = []

    _arrow_source: SnowflakeADBCArrowBatchSource | None = pydantic.PrivateAttr(None)

    @pydantic.root_validator
    def _authentication_is_configured(cls, values: dict) -> dict:
        auth_type = values.get("auth_type")
        if auth_type == "password" and not values.get("password"):
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                "password authentication requires password"
            )
        if auth_type == "key_pair":
            sources = sum(
                values.get(name) is not None for name in ("private_key", "private_key_path")
            )
            if sources != 1:
                raise ValueError(  # noqa: TRY003 # FIXME CoP
                    "key-pair authentication requires exactly one of private_key or "
                    "private_key_path"
                )
        return values

    @property
    @override
    def execution_engine_type(self) -> Type[DuckDBExecutionEngine]:
        return DuckDBExecutionEngine

    def _partner_application(self) -> str:
        from great_expectations.data_context import CloudDataContext

        if isinstance(self._data_context, CloudDataContext):
            return SNOWFLAKE_PARTNER_APPLICATION_CLOUD
        return SNOWFLAKE_PARTNER_APPLICATION_OSS

    def _resolved_connection_values(self) -> dict[str, Any]:
        return self.dict(
            include={
                "account",
                "user",
                "database",
                "schema_",
                "warehouse",
                "role",
                "password",
                "private_key",
                "private_key_path",
                "private_key_passphrase",
                "adbc_driver",
                "adbc_options",
            },
            by_alias=False,
            exclude_none=True,
            config_provider=self._config_provider,
        )

    def get_arrow_source(self) -> SnowflakeADBCArrowBatchSource:
        if self._arrow_source is None:
            values = self._resolved_connection_values()
            self._arrow_source = SnowflakeADBCArrowBatchSource(
                SnowflakeADBCConfig(
                    account=values["account"],
                    username=values["user"],
                    database=values["database"],
                    schema=values["schema_"],
                    warehouse=values["warehouse"],
                    role=values["role"],
                    auth_type=self.auth_type,
                    password=values.get("password"),
                    private_key=values.get("private_key"),
                    private_key_path=values.get("private_key_path"),
                    private_key_passphrase=values.get("private_key_passphrase"),
                    driver=values.get("adbc_driver", str(self.adbc_driver)),
                    application_name=self._partner_application(),
                    result_queue_size=self.result_queue_size,
                    prefetch_concurrency=self.prefetch_concurrency,
                    options=values.get("adbc_options", {}),
                )
            )
        return self._arrow_source

    @override
    def get_execution_engine(self) -> DuckDBExecutionEngine:
        if self._execution_engine is None:
            values = self.dict(
                include={
                    "duckdb_connection_string",
                    "arrow_replay_directory",
                    "arrow_replay_max_arrow_bytes",
                    "arrow_replay_min_free_disk_bytes",
                },
                exclude_none=True,
                config_provider=self._config_provider,
            )
            self._execution_engine = self._execution_engine_type()(
                name=self.name,
                connection_string=values.get("duckdb_connection_string"),
                arrow_replay_strategy=self.arrow_replay_strategy,
                arrow_replay_directory=values.get("arrow_replay_directory"),
                arrow_replay_max_arrow_bytes=values.get("arrow_replay_max_arrow_bytes"),
                arrow_replay_min_free_disk_bytes=values.get("arrow_replay_min_free_disk_bytes", 0),
            )
        return self._execution_engine

    @override
    def test_connection(self, test_assets: bool = True) -> None:
        try:
            self.get_arrow_source().test_connection()
        except Exception as error:
            raise TestConnectionError(cause=error) from error
        if test_assets:
            for asset in self.assets:
                asset._datasource = self
                asset.test_connection()

    def close(self) -> None:
        if self._arrow_source is not None:
            with contextlib.suppress(Exception):
                self._arrow_source.close()
            self._arrow_source = None
        if self._execution_engine is not None:
            with contextlib.suppress(Exception):
                self._execution_engine.close()
            self._execution_engine = None

    @public_api
    def add_table_asset(
        self,
        name: str,
        table_name: str,
        database: Optional[str] = None,
        schema_name: Optional[str] = None,
        batch_metadata: Optional[BatchMetadata] = None,
    ) -> SnowflakeADBCTableAsset:
        return self._add_asset(
            SnowflakeADBCTableAsset(
                name=name,
                table_name=table_name,
                database=database,
                schema=schema_name,
                batch_metadata=batch_metadata or {},
            )
        )

    @public_api
    def add_query_asset(
        self,
        name: str,
        query: str,
        batch_metadata: Optional[BatchMetadata] = None,
    ) -> SnowflakeADBCQueryAsset:
        return self._add_asset(
            SnowflakeADBCQueryAsset(
                name=name,
                query=query,
                batch_metadata=batch_metadata or {},
            )
        )
