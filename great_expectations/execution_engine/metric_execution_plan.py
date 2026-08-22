from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Iterable

from great_expectations.core.id_dict import IDDict, IDDictID

if TYPE_CHECKING:
    from great_expectations.execution_engine.execution_engine import (
        MetricComputationConfiguration,
    )
    from great_expectations.validator.metric_configuration import MetricConfigurationID


class AggregateFunction(str, Enum):
    COUNT = "count"
    MIN = "min"
    MAX = "max"
    SUM = "sum"
    MEAN = "mean"
    MEDIAN = "median"
    STANDARD_DEVIATION_SAMPLE = "standard_deviation_sample"


class ComparisonOperator(str, Enum):
    EQUAL = "="
    NOT_EQUAL = "!="
    LESS_THAN = "<"
    LESS_THAN_OR_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="


class ResultDetailLevel(str, Enum):
    """Observable detail requested from a validation metric."""

    BOOLEAN_ONLY = "BOOLEAN_ONLY"
    BASIC = "BASIC"
    SUMMARY = "SUMMARY"
    COMPLETE = "COMPLETE"


class MetricExpression:
    """Base type for engine-neutral metric expressions."""


class PredicateExpression:
    """Base type for engine-neutral row predicates."""


@dataclass(frozen=True)
class ColumnReference:
    name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ColumnReference.name must not be empty")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class AggregateMetricExpression(MetricExpression):
    """Engine-neutral aggregate expression produced by a metric provider."""

    function: AggregateFunction
    column: ColumnReference | None = None
    distinct: bool = False

    def __post_init__(self) -> None:
        if self.function != AggregateFunction.COUNT and self.column is None:
            raise ValueError(  # noqa: TRY003 # FIXME CoP
                f"Aggregate function {self.function.value!r} requires a column"
            )
        if self.distinct and self.column is None:
            raise ValueError("DISTINCT requires a column")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class ConditionalCountMetricExpression(MetricExpression):
    predicate: PredicateExpression


@dataclass(frozen=True)
class BooleanPredicate(PredicateExpression):
    value: bool


@dataclass(frozen=True)
class NullPredicate(PredicateExpression):
    column: ColumnReference
    is_null: bool


@dataclass(frozen=True)
class ComparisonPredicate(PredicateExpression):
    column: ColumnReference
    operator: ComparisonOperator
    value: object


@dataclass(frozen=True)
class ColumnComparisonPredicate(PredicateExpression):
    left: ColumnReference
    operator: ComparisonOperator
    right: ColumnReference


@dataclass(frozen=True)
class BetweenPredicate(PredicateExpression):
    column: ColumnReference
    lower_bound: object
    upper_bound: object
    include_lower: bool = True
    include_upper: bool = True


@dataclass(frozen=True)
class InSetPredicate(PredicateExpression):
    column: ColumnReference
    values: tuple[object, ...]
    negated: bool = False


@dataclass(frozen=True)
class RegexPredicate(PredicateExpression):
    column: ColumnReference
    pattern: str
    negated: bool = False


@dataclass(frozen=True)
class NotPredicate(PredicateExpression):
    operand: PredicateExpression


@dataclass(frozen=True)
class AndPredicate(PredicateExpression):
    operands: tuple[PredicateExpression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2:  # noqa: PLR2004 # FIXME CoP
            raise ValueError("AndPredicate requires at least two operands")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class OrPredicate(PredicateExpression):
    operands: tuple[PredicateExpression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2:  # noqa: PLR2004 # FIXME CoP
            raise ValueError("OrPredicate requires at least two operands")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class MetricDomain:
    """A normalized compute domain shared by one or more physical metrics."""

    id: IDDictID
    kwargs: IDDict

    @classmethod
    def from_kwargs(cls, kwargs: dict | IDDict | None) -> MetricDomain:
        normalized = IDDict(kwargs or {})
        return cls(id=normalized.to_id(), kwargs=normalized)


@dataclass(frozen=True)
class MetricResultSpec:
    """Result-shape requirements that can affect physical execution."""

    detail: ResultDetailLevel = ResultDetailLevel.BASIC
    partial_unexpected_count: int | None = None
    unexpected_index_columns: tuple[str, ...] = ()
    return_unexpected_index_query: bool = False

    @classmethod
    def from_value_kwargs(cls, value_kwargs: dict | IDDict | None) -> MetricResultSpec:
        result_format = (value_kwargs or {}).get("result_format", ResultDetailLevel.BASIC.value)
        if isinstance(result_format, str):
            return cls(detail=ResultDetailLevel(result_format.upper()))
        if not isinstance(result_format, dict):
            return cls()
        return cls(
            detail=ResultDetailLevel(
                str(result_format.get("result_format", ResultDetailLevel.BASIC.value)).upper()
            ),
            partial_unexpected_count=result_format.get("partial_unexpected_count"),
            unexpected_index_columns=tuple(
                result_format.get("unexpected_index_column_names") or ()
            ),
            return_unexpected_index_query=bool(
                result_format.get("return_unexpected_index_query", False)
            ),
        )


@dataclass(frozen=True)
class ValidationMetric:
    """Logical metric independent of transport and SQL dialect."""

    metric_id: MetricConfigurationID
    domain: MetricDomain
    expression: MetricExpression
    result: MetricResultSpec


@dataclass(frozen=True)
class ValidationPlan:
    """Engine-neutral logical plan adapted from GX metric configurations."""

    metrics: tuple[ValidationMetric, ...]

    @property
    def domains(self) -> tuple[MetricDomain, ...]:
        domains: dict[IDDictID, MetricDomain] = {}
        for metric in self.metrics:
            domains.setdefault(metric.domain.id, metric.domain)
        return tuple(domains.values())

    @classmethod
    def from_computations(
        cls,
        computations: Iterable[MetricComputationConfiguration],
    ) -> ValidationPlan:
        metrics: list[ValidationMetric] = []
        for computation in computations:
            expression = computation.metric_fn
            if not isinstance(expression, MetricExpression):
                raise TypeError(  # noqa: TRY003 # FIXME CoP
                    "ValidationPlan only accepts typed MetricExpression values"
                )
            configuration = computation.metric_configuration
            metrics.append(
                ValidationMetric(
                    metric_id=configuration.id,
                    domain=MetricDomain.from_kwargs(computation.compute_domain_kwargs),
                    expression=expression,
                    result=MetricResultSpec.from_value_kwargs(configuration.metric_value_kwargs),
                )
            )
        return cls(metrics=tuple(metrics))


@dataclass(frozen=True)
class PlannedMetric:
    metric_id: MetricConfigurationID
    expression: MetricExpression
    alias: str


@dataclass(frozen=True)
class FusedMetricQuery:
    domain: MetricDomain
    metrics: tuple[PlannedMetric, ...]


@dataclass(frozen=True)
class MetricPlanDiagnostics:
    logical_metric_count: int
    physical_query_count: int
    scans_avoided: int


@dataclass(frozen=True)
class MetricExecutionPlan:
    """Physical grouping of typed metric expressions into domain-compatible queries."""

    queries: tuple[FusedMetricQuery, ...]

    @property
    def logical_metric_count(self) -> int:
        return sum(len(query.metrics) for query in self.queries)

    @property
    def physical_query_count(self) -> int:
        return len(self.queries)

    @property
    def scans_avoided(self) -> int:
        return max(0, self.logical_metric_count - self.physical_query_count)

    @property
    def diagnostics(self) -> MetricPlanDiagnostics:
        return MetricPlanDiagnostics(
            logical_metric_count=self.logical_metric_count,
            physical_query_count=self.physical_query_count,
            scans_avoided=self.scans_avoided,
        )

    @classmethod
    def from_computations(
        cls,
        computations: Iterable[MetricComputationConfiguration],
    ) -> MetricExecutionPlan:
        return cls.from_validation_plan(ValidationPlan.from_computations(computations))

    @classmethod
    def from_validation_plan(cls, plan: ValidationPlan) -> MetricExecutionPlan:
        domains: dict[IDDictID, MetricDomain] = {}
        grouped_metrics: dict[IDDictID, list[PlannedMetric]] = {}

        for metric in plan.metrics:
            domain = metric.domain
            domains.setdefault(domain.id, domain)
            metrics = grouped_metrics.setdefault(domain.id, [])
            metrics.append(
                PlannedMetric(
                    metric_id=metric.metric_id,
                    expression=metric.expression,
                    alias=f"m{len(metrics)}",
                )
            )

        return cls(
            queries=tuple(
                FusedMetricQuery(domain=domains[domain_id], metrics=tuple(metrics))
                for domain_id, metrics in grouped_metrics.items()
            )
        )
