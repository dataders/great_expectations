# RFC: Columnar validation foundations with ADBC, Arrow, and DuckDB

- **Status:** Phase 1 prototype complete; draft for discussion
- **Target:** Great Expectations Core
- **Scope:** Snowflake and local files as sources; DuckDB as the vNext execution engine
- **RFC required because:** this proposes a new execution engine, new datasource transport boundary, and cross-cutting architectural changes

## Summary

Great Expectations (GX) should build a focused columnar validation path around four separable contracts:

1. a typed validation plan that captures expectation semantics;
2. a transport-neutral `ArrowBatchSource` implemented first with ADBC;
3. a replayable Arrow batch that can remain in memory, use memory-mapped Arrow IPC, or materialize in DuckDB;
4. a DuckDB execution engine for all vNext metric and unexpected-row evaluation.

The initial product scope is intentionally narrow: Snowflake table/query assets, local CSV and
Parquet files, and in-memory Arrow-compatible data. Snowflake performs only safe extraction
projection and row-filter pushdown; DuckDB remains the execution engine for validation semantics.
Ibis, DataFusion, Substrait, pandas execution, additional database backends, and a generic remote
metric engine are not Phase 1 dependencies.

This proposal does **not** claim that SQLAlchemy is inherently row-wise. SQLAlchemy is a SQL toolkit and DBAPI abstraction. It can execute highly efficient warehouse-side aggregate SQL, and a dialect could expose a columnar result path. Row-oriented overhead usually appears when conventional Python DBAPI cursors return `Row` objects through `fetchone`, `fetchmany`, or `fetchall`, or when results are converted into pandas. The architectural limitation is that GX has no first-class, reusable columnar transport contract independent of SQLAlchemy and pandas.

The proposal therefore adds an Arrow-native vNext path while the mature SQLAlchemy and pandas
engines remain available to existing users during migration. The new path always evaluates in
DuckDB. Its source boundary can push safe projection and filtering into Snowflake or DuckDB's
CSV/Parquet scans to avoid transferring or materializing irrelevant data.

## Phase 1 implementation status

Phase 1 now has a reviewable vertical slice on this branch:

- a versioned, JSON-round-trippable `ValidationPlan` with typed domains, schemas, scalars,
  predicates, metrics, success assertions, and diagnostic evidence requests;
- separate logical and physical plans, with aggregate fusion and explain output;
- explicit compiler capability declarations and early rejection of unsupported nodes;
- one typed predicate model compiled by both Snowflake and DuckDB;
- an `ExtractionRequest` plus source capability contract for projection and filtering;
- Snowflake ADBC table/query assets that push projection and filtering into extraction SQL;
- local CSV/Parquet assets that apply projection and filtering to DuckDB's lazy file scan before
  the narrowed relation is materialized once;
- Arrow memory, Arrow IPC, and DuckDB replay strategies with batch-owned cleanup;
- unit, integration, cross-engine parity, and live Snowflake key-pair coverage.

One deliberate boundary remains: GX's current interactive Validator loads a batch before it knows
the complete set of Expectations that will run. Phase 1 therefore exposes explicit extraction
options. Automatic derivation of the minimum projection and safe source filter requires suite-level
planning before batch acquisition; that orchestration change is the next phase. An Expectation's
failure predicate must never be pushed down as a source filter because doing so would change row
counts, denominators, unexpected percentages, and diagnostics.

## Motivation

GX currently has strong expectation semantics but couples datasource, SQL dialect, data movement, and metric execution more tightly than necessary. That coupling produces recurring costs:

- optional database support inherits SQLAlchemy dialect and DBAPI behavior even when a backend already returns Arrow;
- local validation commonly crosses through pandas, creating avoidable conversions and memory amplification;
- adding an execution engine requires reimplementing metric-provider behavior rather than targeting a compact validation plan;
- each backend owns overlapping SQL details, making semantic parity difficult to demonstrate;
- a one-shot Arrow result cannot be reused safely by today's multi-query validation graph without an explicit replay policy;
- users cannot select a predictable memory/disk strategy for large remote results.

ADBC supplies a standard database-to-Arrow boundary. Arrow supplies a language-neutral columnar representation and IPC format. DuckDB supplies an embedded vectorized SQL engine with spill support and strong Arrow interoperability. Together they allow GX to separate “obtain a relation” from “evaluate validation semantics.”

This is not a performance claim by assertion. The design creates a boundary at which performance, type fidelity, authentication, and packaging can be evaluated independently.

## Evidence from the spike

Evidence is consolidated on `codex/adbc-columnar-stack`. Merge commit `9b8f7493c` contains the
DuckDB, Arrow ingestion, replay, typed-metric, and lifecycle foundations. Commit `53d23ac5d`
preserves the native Snowflake connector control. Commit `1f9272bf5` adds the ADBC transport and
opt-in Snowflake ADBC datasource. These are local commits until the branch is published, but they
are now one ancestor chain and can be reviewed and tested together.

The experimental vertical slice now demonstrates:

- key-pair authentication to Snowflake;
- Snowflake query execution through both the direct connector control and Foundry Snowflake ADBC;
- owned `RecordBatchReader` retrieval without pandas or SQLAlchemy;
- ingestion into a native `DuckDBExecutionEngine`;
- successful GX aggregate, column-map, and column-pair expectations executed by DuckDB;
- concrete logical `ValidationPlan` and physical `MetricExecutionPlan` types;
- DuckDB and Snowflake compilation for shared aggregate and predicate expressions;
- compilation and one-query DuckDB fusion for row count, min, max, mean, median, sum,
  sample standard deviation, and distinct count while preserving existing GX metric IDs and
  results;
- typed nullity, literal and column comparison, range, set-membership, regex, boolean,
  negation, and logical predicates used by DuckDB map metrics;
- fused conditional-count queries plus unchanged unexpected values, indices, and query results driven by the same typed predicate tree.

Credentialed tests cover Snowflake key-pair ADBC extraction, Arrow IPC replay, DuckDB expectation
execution, and direct execution of a Snowflake-compiled typed plan. A local parity gate compares
11 representative configurations across DuckDB/Arrow, pandas, and SQLAlchemy/SQLite. This
verifies an end-to-end experimental slice, not production readiness: external-browser auth is
configured but not automated, platform qualification and large-result ADBC benchmarks remain,
and no end-to-end zero-copy claim is made.

The experiment also exposed an important lifecycle constraint: a `pyarrow.RecordBatchReader` is
forward-only. A validation graph that issues multiple metric queries cannot blindly rescan the
same reader. The branch-local prototype serializes the stream once to an engine-owned Arrow IPC
file and lets DuckDB repeatedly scan its memory-mapped buffers. Explicit batch eviction, batch
close, and engine close remove the artifact; a defensive finalizer covers abandoned objects.
This RFC makes replay policy and ownership explicit rather than a hidden engine detail.

## Decisions from spike review

- Consolidate the existing DuckDB, Snowflake, Arrow replay, and datasource prototypes before adding another public surface.
- Use ADBC as the canonical database transport for the new columnar path.
- Make in-memory Arrow, memory-mapped IPC, and DuckDB materialization explicit replay strategies.
- Replace SQLAlchemy metric expressions with a small typed `ValidationPlan` and DuckDB/Snowflake compilers.
- Make metric query fusion a first-class deliverable, not a later optimization.
- Treat semantic parity as a release gate.
- Use `dbt-expectations` only as an optional design inventory and supplementary oracle; it is not required at runtime or for the architecture.
- Defer broad packaging and distribution polish until the end-to-end path and parity corpus are working. A minimal reproducible driver installation remains necessary for development and CI.

## Current architecture

GX has multiple execution paths. The diagram below intentionally distinguishes SQLAlchemy remote execution from pandas materialization; they are not the same thing.

```mermaid
flowchart LR
    E[Expectation] --> MP[Metric providers]
    MP --> EE{Execution engine}

    EE -->|SQL backend| SA[SQLAlchemy SQL construction]
    SA --> DIALECT[SQLAlchemy dialect]
    DIALECT --> DBAPI[DBAPI or vendor driver]
    DBAPI --> WH[(Remote warehouse)]
    WH -->|aggregate rows / unexpected rows| DBAPI
    DBAPI --> ROWS[SQLAlchemy Result / Row values]
    ROWS --> RESULT[GX metric results]

    EE -->|in-memory path| PE[PandasExecutionEngine]
    PE --> DF[pandas DataFrame]
    DF --> PY[NumPy / pandas operations]
    PY --> RESULT
```

### What this architecture does well

- Warehouse-side SQL aggregation avoids extracting whole tables for many expectations.
- SQLAlchemy provides mature connection pooling, transactions, SQL construction, and a large dialect ecosystem.
- pandas remains familiar, debuggable, and appropriate for many in-memory datasets.
- Existing metric providers encode years of backend behavior and compatibility.

### Where row-oriented behavior enters

SQLAlchemy itself is **not** a row-wise data format. Its normal result facade, however, is modeled around DBAPI cursors and sequences of `Row` values. Drivers may internally use columnar formats or expose separate Arrow APIs, but those capabilities are not represented by GX's shared execution contract. pandas conversion can add another allocation and type-conversion boundary.

The practical issue is therefore not “SQLAlchemy bad because rows.” It is:

> GX lacks a first-class columnar transport boundary, so backend-specific Arrow capabilities cannot be selected, tested, or replayed consistently.

## Proposed architecture

```mermaid
flowchart LR
    E[Expectation configuration] --> PLAN[Typed ValidationPlan]
    PLAN --> EXTRACT[Safe projection/filter extraction plan]
    EXTRACT --> ADBC[ADBC ArrowBatchSource]
    ADBC --> DB[(Snowflake)]
    DB --> STREAM[Arrow RecordBatchReader]
    STREAM --> REPLAY{ReplayableBatch policy}
    REPLAY -->|small| TABLE[In-memory Arrow Table]
    REPLAY -->|large / few scans| IPC[Arrow IPC file + mmap]
    REPLAY -->|many scans / complex work| TEMP[DuckDB temporary table]
    TABLE --> DUCK[DuckDBExecutionEngine]
    IPC --> DUCK
    TEMP --> DUCK
    DUCK --> RESULT[GX ValidationResult]
```

### Architectural principle

Transport, replay, and execution must be independently replaceable:

- **Transport** answers: how does GX execute source SQL and obtain typed batches?
- **Replay** answers: how does GX make a one-shot source safe for the validation graph?
- **Execution** answers: where and how are metric queries evaluated?
- **Semantics** answer: what counts as success and what result details are required?

ADBC is the canonical Snowflake transport abstraction for the new columnar path, not the
expectation compiler. DuckDB is the canonical execution target. Source pushdown is limited to
semantics-preserving extraction projection and filtering.

## Proposed contracts

Names are illustrative and remain internal during the first phases.

```python
class ArrowBatchSource(Protocol):
    def execute(self, query: SourceQuery) -> pyarrow.RecordBatchReader: ...
    def get_table_schema(self, table: TableReference) -> pyarrow.Schema: ...
    def test_connection(self) -> None: ...
    def close(self) -> None: ...


class ReplayableBatch(Protocol):
    @property
    def schema(self) -> pyarrow.Schema: ...

    def register(self, connection: duckdb.DuckDBPyConnection, name: str) -> None: ...
    def close(self) -> None: ...


class ValidationPlan(Protocol):
    domains: Sequence[MetricDomain]
    metrics: Sequence[MetricExpression]
    result_format: ResultFormat
```

Expected concrete implementations:

- `AdbcArrowBatchSource`
- `SnowflakeConnectorArrowBatchSource` as a benchmark and correctness control during migration
- `InMemoryArrowBatch`
- `IpcReplayableBatch`
- `DuckDBMaterializedBatch`
- a compatibility adapter from existing metric configurations to `ValidationPlan`

Resource ownership must be explicit. A replayable batch owns any Arrow table, memory map, file descriptor, temporary file, and DuckDB registration needed to keep buffers valid. Cleanup happens deterministically on batch/context close and defensively at process exit.

## Why ADBC

ADBC defines database connectivity around Arrow data. Its value to GX is an abstraction aligned with analytical transfer. This RFC chooses that abstraction for the new columnar path; individual drivers still require compatibility qualification.

Potential advantages:

- `RecordBatchReader` is a shared result boundary across supported databases;
- schema and type information remain columnar through transport;
- transport implementations can be benchmarked behind one contract;
- the driver manager reduces Python-level vendor branching;
- Arrow C Data and IPC interfaces improve interoperability with DuckDB and other engines;
- future engines can consume the same batch source without inheriting SQLAlchemy.

ADBC does not replace SQL compilation, expectation semantics, or execution policy. It also does not guarantee zero-copy network transfer. Drivers decode network responses into Arrow buffers, and implementations can allocate or transform along the way.

### Snowflake driver installation and qualification

The Snowflake ADBC driver is distributed through the ADBC driver ecosystem and can be installed through Columnar's `dbc` registry tooling. GX should pin and qualify a specific driver release for each supported platform. This is release engineering for the chosen architecture, not a gate on whether ADBC is the abstraction.

The Snowflake implementation uses native/shared-library delivery built from Go code. That has real packaging consequences:

- platform and architecture coverage must match supported GX environments;
- shared-library discovery and ADBC manifest configuration must be reliable;
- binaries require checksums, provenance, vulnerability response, and reproducible installation guidance;
- GX must decide whether drivers are user-installed, extra-managed, or bundled;
- failure messages must distinguish missing manager, missing manifest, incompatible binary, and authentication failure;
- pure-Python installation expectations may no longer hold for this optional path.

Initial rollout should ship ADBC in a dedicated optional extra or deployment-image layer so core users who do not use database-backed columnar validation do not download unrelated native artifacts.

## Why DuckDB

DuckDB provides a compact local SQL execution target with:

- vectorized, columnar operators;
- direct Arrow registration;
- SQL support broad enough for a meaningful expectation subset;
- explicit memory limits and temporary-directory spilling;
- one runtime capable of evaluating batches from multiple source systems;
- an explainable place to fuse related metrics and reduce repeated scans.

DuckDB also changes the cost model. Pulling a large warehouse table to a laptop can be dramatically worse than pushing aggregates to the warehouse. The proposed policy must preserve remote execution when it is cheaper, safer, or required for data residency.

DuckDB is therefore a local execution option and semantic normalization layer, not a universal replacement for warehouse-side computation.

## Arrow replay and the meaning of zero-copy

“Zero-copy” must always name a boundary.

- An ADBC driver can return Arrow buffers without constructing Python row objects.
- DuckDB can scan compatible Arrow buffers through Arrow interoperability.
- An in-memory `pyarrow.Table` can be scanned repeatedly while its buffers remain alive.
- A memory-mapped IPC file can expose file-backed Arrow buffers without allocating a second complete Arrow dataset on read.
- Writing an IPC file is still a serialization pass and writes every result byte.
- DuckDB operators may allocate internal vectors, hash tables, sort runs, and result buffers.
- Materializing into a DuckDB table copies/encodes data into DuckDB-managed storage.

Consequently, the proposed claim is:

> Arrow-native transport and replay minimize Python-object conversion and unnecessary full-dataset copies; no blanket end-to-end zero-copy guarantee is made.

The relevant copy boundaries differ by strategy:

```mermaid
flowchart LR
    SF[(Snowflake result)] -->|network decode into Arrow buffers| RBR[RecordBatchReader]
    RBR -->|retain buffers| MEM[In-memory Arrow table]
    RBR -->|serialize once| FILE[Arrow IPC file]
    FILE -->|memory-map; no second full read buffer| MMAP[File-backed Arrow arrays]
    RBR -->|copy / encode once| DT[DuckDB temporary table]
    MEM -->|vectorized scan| OP[DuckDB operators]
    MMAP -->|vectorized scan| OP
    DT -->|native scan| OP
    OP -->|operator and result allocations| GX[GX metric results]
```

This diagram deliberately labels the unavoidable work. Arrow avoids Python row-object
materialization; it does not eliminate network decoding, IPC serialization, DuckDB operator
state, or result allocation.

### Replay policy

| Workload | Candidate strategy | Benefit | Cost |
|---|---|---|---|
| Small batch, repeated scans | In-memory Arrow table | Simple; repeated Arrow scans | Full batch retained in RAM |
| Large batch, few or moderate scans | Arrow IPC file + memory map | Bounded writer memory; OS paging; replayable | One serialization/write; repeated file scans |
| Many scans, joins, sorts, or complex filters | DuckDB temporary table | Optimized repeated local work; spill support | One materialization into DuckDB storage |
| Compatible metrics over same domain | Fused DuckDB query | One source scan for several metrics | Requires validation-plan scheduling changes |
| Remote-compatible aggregates | Push down to source | Minimal transfer | Dialect-specific compilation; warehouse cost |

Policy must initially be explicit configuration. Automatic thresholds should be introduced only after benchmark evidence.

### IPC lifecycle

`IpcReplayableBatch` should:

1. create a securely permissioned temporary file in a configurable cache directory;
2. stream record batches into Arrow IPC file format;
3. close the writer and reopen through `pyarrow.memory_map`;
4. keep the memory map and Arrow objects alive for the DuckDB registration lifetime;
5. delete the artifact on deterministic close unless cache reuse was explicitly requested;
6. record schema, source fingerprint, query fingerprint, creation time, and format version separately from credentials;
7. enforce size, age, and disk-pressure limits.

Persistent cross-run caching is a later feature because query results can contain sensitive data and can become stale.

## Optional lessons from `dbt-expectations`

A local comparison found:

- 62 `expect_*.sql` expectation macros in `dbt-expectations`;
- 47 filename-level overlaps with the 60 GX core expectation modules in the compared checkout;
- generalized primitives including `expression_is_true`, `equal_expression`, and `expression_between`;
- backend differences isolated through `adapter.dispatch` for functions and expectation SQL.

The overlap spans the same initial semantic families exercised by this spike: table row counts;
column min, max, mean, median, and sum; nullity; bounded ranges; set membership; regex matching;
and column-pair equality and ordering. The remaining macros identify the next useful plan nodes:
distinct-set comparisons, quantiles, ordered series, multi-column uniqueness, cross-table metrics,
and date-recency predicates. This is an inventory for prioritizing typed nodes, not a proposal to
translate macro source mechanically.

This is supporting evidence that much of the expectation surface can be represented by a smaller semantic vocabulary plus dialect capabilities. The architecture does not depend on this repository or its Jinja macros.

GX may use `dbt-expectations` as a supplementary semantic reference and conformance corpus, but must not embed its Jinja runtime. dbt schema tests conventionally return failing rows. GX additionally requires observed values, metric dependencies, partial unexpected counts/lists, result formats, exception information, and stable JSON-serializable results. Direct macro execution would preserve syntax while losing GX's richer contract.

The proposed direction is a typed `ValidationPlan`:

```text
Expectation
  -> domain and row predicate
  -> metric expressions
  -> success predicate
  -> result-detail requests
  -> execution capability requirements
```

SQL compilers can then lower the plan to Snowflake, DuckDB, or another engine. Common primitives remain shared; dialect differences become explicit capabilities rather than scattered subclasses or Jinja dispatch.

## Query fusion as a core capability

Replacing SQLAlchemy with one DuckDB query per existing metric would reproduce much of the
current orchestration overhead on a faster engine. `ValidationPlan` should instead group metrics
that share a batch, domain, row condition, and grouping keys, then emit one aggregate query where
semantics permit:

```sql
SELECT
    count(*) AS table_row_count,
    count(value) AS column_nonnull_count,
    count(*) - count(value) AS column_null_count,
    min(value) AS column_min,
    max(value) AS column_max,
    avg(value) AS column_mean
FROM gx_batch
WHERE <shared row condition>
```

Unexpected-row queries remain separate when result format requests examples or complete rows.
The planner must preserve GX metric IDs, dependencies, exception behavior, and result formatting
while allowing one physical query to satisfy many logical metrics. Fusion effectiveness should
be observable as logical metric count, physical query count, scans avoided, and bytes scanned.

## Architecture comparison

| Dimension | pandas engine | SQLAlchemy engine | Direct Snowflake connector | Ibis + connector | ADBC + DuckDB proposal |
|---|---|---|---|---|---|
| Primary abstraction | DataFrame | SQL/DBAPI | Vendor API | Relational expressions/backend | Arrow transport + local SQL |
| Typical data shape in GX boundary | pandas columns | SQLAlchemy results / scalars | Arrow or Python rows, API-specific | Arrow when requested | Arrow batches |
| Metric execution | Local pandas/NumPy | Usually remote database | Must be built | Remote expressions or extracted Arrow | Local DuckDB, with optional remote pushdown |
| Multi-database portability | Data already local | Mature dialect ecosystem | Snowflake only | Broad backend API, uneven features | Shared ADBC API, driver maturity varies |
| Relational compiler | pandas operations | SQLAlchemy expressions | Raw SQL | Ibis | Typed GX plan plus SQL compilers |
| Replay story | DataFrame retained in RAM | Re-execute remote SQL | Caller-defined | Caller-defined | Explicit memory / IPC / DuckDB policy |
| Row-object avoidance | After conversion | Not guaranteed by common DBAPI path | Yes with Arrow APIs | Yes with Arrow export | Contractual Arrow boundary |
| Dependency/distribution | Python/native wheels | Python + DB drivers | Vendor Python package | Ibis + backend dependencies | Driver manager + native shared driver + DuckDB |
| Best fit | Small in-memory data | Warehouse pushdown and mature support | Snowflake-specific control | Cross-backend expression building | Columnar extraction and consistent local execution |

## Alternatives considered

### 1. Preserve status quo

Continue improving pandas and SQLAlchemy engines. Lowest migration risk and retains mature backend coverage. It does not create a common Arrow boundary or solve replay and local vectorized execution as reusable concepts.

### 2. Use the Snowflake Python connector directly

The connector already exposes Arrow batch retrieval and is vendor-supported. It is the correct benchmark and correctness control while the ADBC path reaches parity, but it does not provide the cross-database abstraction selected by this RFC.

### 3. Standardize on Ibis

Ibis provides a strong relational expression API and compilers for many backends. It proved useful in the spike. For table assets and raw query assets, however, it can be an additional layer over the Snowflake connector without replacing replay or local execution. Ibis should remain an optional compiler candidate, not become the mandatory transport API unless evaluation shows clear semantic leverage.

### 4. Use ADBC without DuckDB

ADBC could feed pandas, PyArrow compute, DataFusion, Polars, or custom streaming aggregators. This separates transport but does not provide one mature SQL target for the existing metric surface. It remains a useful incremental first phase.

### 5. Use DuckDB with connector-specific Arrow APIs

This is simpler for Snowflake and matches the current spike. It validates the execution architecture but repeats transport integration for every source, so it is evidence and migration scaffolding rather than the target architecture.

### 6. Always materialize into DuckDB

Simple and robust for repeated metrics. It introduces an avoidable copy and disk/write amplification for small batches or few metrics. Replay should be policy-driven.

### 7. Always write Arrow IPC

IPC gives replay and memory mapping but is not universally optimal. Many repeated aggregations can be faster after DuckDB-native materialization, while small data is simpler in memory. IPC is one strategy, not the architecture.

### 8. Compile every metric to one remote query

This minimizes transfer and should be pursued where possible. Some expectations require unexpected rows, cross-table work, multiple passes, or functions whose dialect behavior varies. A typed plan can improve query fusion without making it the only execution mode.

## Security and authentication

The new path must meet or exceed existing datasource security behavior.

- Resolve secrets through the existing config-provider boundary; never serialize resolved credentials into batch metadata or cache keys.
- Support key-pair/JWT credentials for unattended execution. The spike verified key-pair connectivity.
- Support external-browser authentication for interactive local development, but do not depend on it in CI or headless runtimes.
- Never log private-key material, passwords, OAuth tokens, connection URIs containing credentials, or expanded driver options.
- Prefer private-key file references or secret handles over copying key contents into Python strings where driver APIs allow.
- Create temporary IPC artifacts with user-only permissions and configurable approved directories.
- Treat IPC and DuckDB spill files as plaintext extracts unless filesystem encryption or an encrypted cache implementation is explicitly configured.
- Delete ephemeral artifacts deterministically and document crash-recovery cleanup.
- Include query tags/application names without leaking expectation parameters or sensitive predicates.
- Preserve TLS verification; any insecure transport option must be rejected or require an explicit unsafe development override.

## Compatibility

- Existing datasource configurations, SQLAlchemy execution engines, pandas engines, checkpoints, suites, and validation-result schemas remain supported.
- The first public feature is additive and opt-in.
- Existing Expectations reach the new engine through compatibility planning adapters; users do not rewrite suites.
- Unsupported expectations fail capability negotiation before source extraction, with an actionable reason and supported alternatives.
- Result parity is defined at the GX result-contract level, not byte-for-byte SQL equality.
- Numeric tolerance, null semantics, timestamp zones, collation, regular expressions, identifier case, JSON, binary, geography, and decimal precision require explicit compatibility tests.
- The proposal does not change canonical JSON schema versions in its first phase.

## Benchmark and evaluation gates

No engine or transport becomes a recommended default before it clears published gates against representative workloads.

### Transport comparison

Compare Snowflake Python connector Arrow fetch, Ibis's Snowflake Arrow export, and Snowflake ADBC using identical credentials, warehouse, query, result-set cache state, and batch size.

Measure:

- cold and warm connection latency;
- time to first Arrow batch;
- total extraction throughput;
- peak RSS and Arrow allocator bytes;
- CPU time;
- bytes received and local bytes written;
- cancellation latency and cleanup;
- retry behavior under injected connection failures;
- schema/type fidelity.

### Replay comparison

For at least 1 GiB, 5 GiB, and 20 GiB logical results where infrastructure permits, compare:

1. reusable in-memory Arrow table;
2. Arrow IPC file plus memory map;
3. DuckDB temporary table with configured spill;
4. fused single-scan metric query;
5. remote aggregate pushdown.

Vary metric count, selectivity, concurrency, and expectation result format. Record first-result latency, total validation latency, peak RSS, disk written, scan bytes, cleanup time, and failure behavior under memory/disk limits.

### Initial local replay measurements

The spike includes a reproducible synthetic benchmark for the first three replay strategies.
Each row contains fixed-width Arrow columns totaling 20 logical bytes, and each scan executes
the same DuckDB aggregate. Times are wall-clock seconds; RSS is process peak resident memory.

| Logical result | Scans | Strategy | Build | Scans | Total | Peak RSS | IPC bytes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 100 MB | 5 | In-memory Arrow | 0.092 | 0.044 | 0.136 | 424 MB | - |
| 100 MB | 5 | IPC + mmap | 0.170 | 0.041 | 0.211 | 440 MB | 100 MB |
| 100 MB | 5 | DuckDB table | 0.107 | 0.034 | 0.141 | 500 MB | - |
| 500 MB | 5 | In-memory Arrow | 0.162 | 0.106 | 0.269 | 855 MB | - |
| 500 MB | 5 | IPC + mmap | 0.589 | 0.108 | 0.697 | 930 MB | 500 MB |
| 500 MB | 5 | DuckDB table | 0.148 | 0.103 | 0.251 | 1,294 MB | - |
| 1 GB | 5 | In-memory Arrow | 0.443 | 0.346 | 0.789 | 1,278 MB | - |
| 1 GB | 5 | IPC + mmap | 1.362 | 0.217 | 1.579 | 1,217 MB | 1.00 GB |
| 1 GB | 5 | DuckDB table | 0.354 | 0.257 | 0.611 | 1,577 MB | - |
| 1 GB | 20 | In-memory Arrow | 0.412 | 1.307 | 1.719 | 1,339 MB | - |
| 1 GB | 20 | IPC + mmap | 1.449 | 1.229 | 2.678 | 1,222 MB | 1.00 GB |
| 1 GB | 20 | DuckDB table | 0.455 | 1.258 | 1.713 | 1,626 MB | - |

These results reject “IPC is faster” as a general claim. On this machine, IPC paid a substantial
one-time write cost and was slower overall. At 1 GB and 20 scans it used about 404 MB less peak
RSS than DuckDB materialization and about 117 MB less than the in-memory Arrow path, while
creating a replayable file that the OS can page. In-memory Arrow and DuckDB materialization were
effectively tied on total time for that case, with Arrow using less peak RSS.

The measurements are directional, not acceptance evidence: they use generated local data, a
warm local filesystem, one process per strategy, DuckDB 1.5.5, and no Snowflake transfer. Peak
RSS includes interpreter/import overhead and counts resident mapped pages, which are more
readily reclaimable than anonymous heap. The result supports an explicit policy, not a universal
default: memory for small-to-medium replay, DuckDB for complex repeated work, and IPC when a
file-backed/recoverable memory profile is worth its serialization cost.

### Correctness corpus

Require parity tests for:

- null-heavy data and empty datasets;
- quoted and mixed-case identifiers;
- maximum Snowflake numeric precision and scale;
- timestamp variants and daylight-saving transitions;
- binary, array, object/variant, geography, and invalid UTF-8 boundaries where supported;
- NaN and infinity behavior;
- regex and collation behavior;
- grouped metrics, quantiles, unexpected rows, and complete result formats.

Overlapping `dbt-expectations` macros may be used as an additional semantic oracle where useful, while GX expected results remain authoritative. Completion of that comparison is not a release gate.

### Initial acceptance gates

- No correctness regression in the agreed expectation subset.
- No credential or extracted-data leakage in logs and metadata.
- Bounded-memory behavior for a result larger than configured DuckDB memory.
- Clean, deterministic artifact lifecycle after success, failure, and cancellation.
- Supported wheels/shared libraries for GX's target OS and CPU matrix, or clear optional installation errors.
- Snowflake ADBC must meet correctness, authentication, cancellation, and operational reliability requirements. Performance regressions must be measured and addressed, but the shared Arrow-native contract is the architectural decision.

## Phased migration

The original phase numbering below describes upstreamable delivery slices. The branch has already
implemented prototypes across Phases 0-5 because a credible Phase 1 architecture needed a complete
vertical slice. “Prototype complete” does not mean the production gates in Phase 6 are complete.

| Phase | Branch status | Remaining production work |
|---|---|---|
| 0: consolidation | Complete | Publish a reviewable RFC/PR stack |
| 1: ADBC transport | Prototype complete | Cancellation, telemetry, platform matrix, browser-auth exercise |
| 2: replay lifecycle | Complete | Larger-scale disk-pressure and platform qualification |
| 3: typed plan | Initial subset and suite preflight complete | Broader expectation coverage |
| 4: fusion | Initial aggregate subset complete | Grouped metrics and broader diagnostics |
| 5: opt-in datasource | Prototype complete | Public API/schema/docs and acceptance gates |
| 6: production readiness | Not complete | Benchmarks, packaging, security and correctness corpus |

```mermaid
flowchart TD
    P0[Phase 0: consolidate existing spikes] --> P1[Phase 1: ADBC ArrowBatchSource]
    P1 --> P2[Phase 2: replay policy integrated with batch lifecycle]
    P2 --> P3[Phase 3: typed ValidationPlan and SQL compilers]
    P3 --> P4[Phase 4: fused metric execution]
    P4 --> G{Semantic and operational parity gates?}
    G -->|no| FIX[Close parity gaps]
    FIX --> P3
    G -->|yes| P5[Phase 5: opt-in Snowflake ADBC datasource]
    P5 --> P6[Phase 6: expand coverage and production packaging]
```

### Phase 0: consolidate the experiments

- Consolidate the active DuckDB engine, Snowflake datasource, Arrow ingestion, and replay worktrees into a reviewable stack.
- Preserve the current Ibis/connector/DuckDB slice as evidence, not target plumbing.
- Preserve the implemented IPC memory-map replay and its reproducible local benchmark.

### Phase 1: ADBC transport boundary

- Land `ArrowBatchSource` as private API.
- Implement Snowflake ADBC as the production transport and retain the direct connector as a test oracle during migration.
- Add resource ownership, cancellation, telemetry, and schema tests.
- Prove key-pair and external-browser authentication and run live transport benchmarks.

### Phase 2: replay lifecycle

- Add in-memory, IPC, and DuckDB-materialized strategies.
- Expose explicit experimental configuration.
- Establish memory, disk, and cleanup observability.
- Make every raw `RecordBatchReader` single-consumption by construction.

Implemented Phase 2 controls include a maximum Arrow-byte budget across all three replay
strategies, a minimum-free-disk reserve for IPC replay, user-only (`0600`) IPC artifacts,
per-batch rows/record-batches/Arrow-bytes/storage-bytes diagnostics, and observable close/cleanup
outcomes. Limit breaches, interrupted readers, failed cancellation, abandoned objects, batch
eviction, and engine close are covered by cleanup tests. The limits are configured on the
Snowflake ADBC datasource and enforced by the DuckDB execution engine; no raw reader can be
replayed directly.

### Phase 3: validation plans and SQLAlchemy replacement

- Define the typed expectation-domain, predicate, metric, and result-detail IR.
- Adapt an initial expectation subset without constructing SQLAlchemy expressions.
- Compile validation metrics to DuckDB SQL and safe extraction predicates to Snowflake SQL.

The first suite preflight now runs before batch acquisition. For the typed expectation subset it
derives the minimum required columns from domains, structured row conditions, column pairs, and
unexpected-index evidence requests. A shared structured row condition is pushed to the source only
when every Expectation has the identical condition; mixed conditions remain in DuckDB. Unknown,
query-based, pass-through, or schema-sensitive Expectations fall back to all columns. This makes
projection/filter pushdown automatic without ever treating an Expectation failure predicate as a
source filter.

### Phase 4: query fusion

- Fuse compatible aggregate metrics by batch, domain, filter, and grouping keys.
- Preserve separate unexpected-row queries when required by result format.
- Expose logical-metric to physical-query diagnostics.

### Phase 5: parity-gated opt-in datasource

- Validate against authoritative GX SQLAlchemy and pandas results across the correctness corpus.
- Publish the experimental Snowflake ADBC-to-DuckDB path only after acceptance gates pass.
- Keep the direct connector control in the benchmark and parity harness until ADBC qualification is complete.

### Phase 6 and beyond

- Expand expectation coverage based on measured user value.
- Keep additional ADBC databases outside the initial Snowflake/local-file scope.
- Complete broad platform packaging, installation UX, and production documentation.
- Change defaults only through a separate RFC backed by production evidence.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Local extraction is slower/costlier than pushdown | Poor latency, egress, warehouse waste | Cost-based capability policy; retain remote engine |
| ADBC driver maturity varies | Crashes, auth gaps, type drift | Pin and qualify each driver; block release on parity failures |
| Native shared-library installation is fragile | Support burden | Optional extra, manifest diagnostics, platform CI |
| One-shot readers are accidentally rescanned | Wrong or empty results | Replayable type system; consume raw reader once |
| IPC/temp files expose data | Security incident | Secure permissions, ephemeral defaults, cleanup, documented encryption boundary |
| Disk pressure during replay | Validation failure or host impact | Quotas, preflight checks, configurable directories, cleanup telemetry |
| DuckDB and Snowflake semantics differ | False passes/failures | Typed capabilities, parity corpus, remote fallback |
| New plan layer duplicates metric providers | Maintenance cost | Narrow subset, generated/conformance tests, incremental migration |
| “Zero-copy” marketing overstates reality | Loss of trust | Boundary-specific metrics and language only |
| ADBC, Arrow, and DuckDB expand dependency surface | Larger matrix | Dedicated extra/image layer and platform CI |

## Observability

The experimental path should emit structured, secret-free diagnostics:

- transport implementation and version;
- source query ID where available;
- schema fingerprint;
- batch count and rows;
- bytes received, Arrow allocator peak, and spill bytes;
- replay strategy and artifact size;
- time to first batch, extraction time, replay-build time, and metric time;
- number of DuckDB scans and fused metrics;
- cleanup outcome;
- fallback reason.

These fields are necessary to make execution-policy decisions evidence-based.

## Non-goals

- Removing SQLAlchemy or pandas in this RFC.
- Replacing all existing metric providers at once.
- Executing arbitrary user Python inside DuckDB.
- Promising that all ADBC drivers behave identically.
- Making Ibis a required dependency.
- Persistently caching sensitive source data by default.
- Claiming end-to-end zero-copy transfer.
- Automatically choosing execution policy before benchmarks exist.
- Changing public expectation configuration or validation-result JSON schemas in the initial rollout.

## Open questions

1. Should `ArrowBatchSource` be public, plugin-facing API or remain internal until two independent transports ship?
2. Which expectation subset gives enough coverage to validate the `ValidationPlan` design?
3. How should execution policy account for warehouse compute cost, egress, data residency, and local disk sensitivity?
4. Should IPC caches ever survive a validation run? If yes, what encryption, invalidation, and access-control contract is required?
5. Can DuckDB scan memory-mapped Arrow IPC through the stable PyArrow registration path with acceptable lifetime semantics on every supported platform, or is a DuckDB extension required?
6. Should local development install the pinned driver through a GX extra/helper while production images install it explicitly with `dbc`?
7. Which auth modes must block experimental release: key pair, external browser, OAuth, workload identity, or private connectivity?
8. Where should remote pushdown end and local DuckDB execution begin for unexpected-row result formats?
9. Can multiple expectation metrics over the same domain be fused without changing observable GX behavior?

## Disclosures and limitations

- This document is a proposal, not an accepted GX design.
- The supporting code is an experimental branch and must not be presented as production support.
- Live validation confirms key-pair Snowflake ADBC → Arrow IPC → DuckDB → GX, plus Snowflake
  execution of the shared typed aggregate/predicate compiler.
- Local synthetic replay benchmarks cover in-memory Arrow, memory-mapped IPC, and DuckDB materialization up to a 1 GB logical result; they do not include Snowflake transfer or ADBC.
- A typed aggregate-plan slice is implemented for eight DuckDB metrics and has demonstrated four
  compatible metrics fused into one physical query through the existing `ValidationGraph`.
- The typed predicate slice covers null/non-null, literal comparison, column-pair comparison,
  between, in-set, and regex conditions; two independent unexpected-count metrics over one
  domain have been fused into one physical query while detailed result formats remain compatible.
- The semantic parity gate covers 11 configurations, not the full GX expectation catalog. It
  intentionally records that pandas and SQL backends already differ for some null comparisons;
  parity policy must define an authoritative contract rather than blindly choosing one backend.
- Foundry Snowflake ADBC 1.13.0 is installed and credentialed smoke tests pass. Large-result
  transport benchmarks, multi-platform driver qualification, automated external-browser auth,
  and source query-ID capture remain open production gates.
- The 62/47/60 `dbt-expectations` comparison is filename-level analysis of local checkouts, not proof of semantic equivalence.
- Driver versions, stewardship, registry metadata, and platform support can change. Release qualification must use pinned artifacts and current primary documentation.
- Benchmarks must separate Snowflake result-cache effects from transport and execution effects.

## Decision requested

Approve ADBC, Arrow replay, and DuckDB as the foundation of a new additive columnar execution path, delivered through these bounded increments:

1. private `ArrowBatchSource` and `ReplayableBatch` interfaces;
2. a production ADBC Snowflake implementation plus a temporary direct-connector parity harness;
3. in-memory Arrow, Arrow IPC memory-map, and DuckDB materialization strategies;
4. a typed validation-plan proof for a representative expectation subset;
5. published correctness and benchmark results;
6. an opt-in public Snowflake ADBC datasource after correctness and operational gates pass.

Success means GX gains a measured, modular columnar path while preserving existing users' behavior. Individual transport or execution failures cause a release to be fixed or delayed; they do not send the architecture back through SQLAlchemy or pandas.

## References

- [GX contributing guide: Requesting comment on larger changes](./CONTRIBUTING.md#requesting-comment-on-larger-changes)
- [SQLAlchemy engine and `CursorResult` documentation](https://docs.sqlalchemy.org/en/21/core/connections.html)
- [Apache Arrow ADBC drivers](https://arrow.apache.org/adbc/main/driver/index.html)
- [ADBC Snowflake driver documentation](https://adbc-drivers.org/drivers/snowflake/)
- [Columnar `dbc` driver manager](https://docs.columnar.tech/dbc/)
- [Apache Arrow memory and I/O interfaces](https://arrow.apache.org/docs/python/memory.html)
- [Apache Arrow IPC API](https://arrow.apache.org/docs/python/api/ipc.html)
- [`dbt-expectations` generalized `expression_is_true`](https://github.com/metaplane/dbt-expectations/blob/main/macros/schema_tests/_generalized/expression_is_true.sql)
- [`dbt-expectations` generalized `equal_expression`](https://github.com/metaplane/dbt-expectations/blob/main/macros/schema_tests/_generalized/equal_expression.sql)
- [`dbt-expectations` generalized `expression_between`](https://github.com/metaplane/dbt-expectations/blob/main/macros/schema_tests/_generalized/expression_between.sql)
