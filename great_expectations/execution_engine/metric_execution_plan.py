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
    STANDARD_DEVIATION_SAMPLE = "standard_deviation_sample"


class ComparisonOperator(str, Enum):
    EQUAL = "="
    NOT_EQUAL = "!="
    LESS_THAN = "<"
    LESS_THAN_OR_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="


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
class PlannedMetric:
    metric_id: MetricConfigurationID
    expression: MetricExpression
    alias: str


@dataclass(frozen=True)
class FusedMetricQuery:
    domain: MetricDomain
    metrics: tuple[PlannedMetric, ...]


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

    @classmethod
    def from_computations(
        cls,
        computations: Iterable[MetricComputationConfiguration],
    ) -> MetricExecutionPlan:
        domains: dict[IDDictID, MetricDomain] = {}
        grouped_metrics: dict[IDDictID, list[PlannedMetric]] = {}

        for computation in computations:
            expression = computation.metric_fn
            if not isinstance(expression, MetricExpression):
                raise TypeError(  # noqa: TRY003 # FIXME CoP
                    "MetricExecutionPlan only accepts typed MetricExpression values"
                )

            domain = MetricDomain.from_kwargs(computation.compute_domain_kwargs)
            domains.setdefault(domain.id, domain)
            metrics = grouped_metrics.setdefault(domain.id, [])
            metrics.append(
                PlannedMetric(
                    metric_id=computation.metric_configuration.id,
                    expression=expression,
                    alias=f"m{len(metrics)}",
                )
            )

        return cls(
            queries=tuple(
                FusedMetricQuery(domain=domains[domain_id], metrics=tuple(metrics))
                for domain_id, metrics in grouped_metrics.items()
            )
        )
