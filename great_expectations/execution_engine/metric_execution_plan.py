from __future__ import annotations

import base64
import datetime
import decimal
import json
import math
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, Mapping, cast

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


class ScalarType(str, Enum):
    """Portable scalar types shared by Arrow-backed validation engines."""

    NULL = "null"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    FLOAT = "float"
    DECIMAL = "decimal"
    STRING = "string"
    BINARY = "binary"
    DATE = "date"
    TIME = "time"
    TIMESTAMP = "timestamp"


@dataclass(frozen=True)
class DataType:
    """Engine-neutral logical type with Arrow-compatible parameters."""

    kind: ScalarType
    nullable: bool = True
    precision: int | None = None
    scale: int | None = None
    timezone: str | None = None

    def __post_init__(self) -> None:
        if self.kind is ScalarType.DECIMAL:
            if self.precision is None or self.scale is None:
                raise ValueError("decimal types require precision and scale")  # noqa: TRY003 # FIXME CoP
            if self.precision <= 0 or self.scale < 0 or self.scale > self.precision:
                raise ValueError("invalid decimal precision or scale")  # noqa: TRY003 # FIXME CoP
        elif self.precision is not None or self.scale is not None:
            raise ValueError("precision and scale are only valid for decimal types")  # noqa: TRY003 # FIXME CoP
        if self.timezone is not None and self.kind is not ScalarType.TIMESTAMP:
            raise ValueError("timezone is only valid for timestamp types")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class ScalarValue:
    """Typed scalar that can be rendered consistently by backend compilers."""

    data_type: DataType
    value: bool | int | float | str | None

    @classmethod
    def from_python(  # noqa: C901, PLR0911, PLR0912 # FIXME CoP
        cls, value: object
    ) -> ScalarValue:
        if isinstance(value, ScalarValue):
            return value
        if value is None:
            return cls(DataType(ScalarType.NULL), None)
        if isinstance(value, bool):
            return cls(DataType(ScalarType.BOOLEAN, nullable=False), value)
        if isinstance(value, int):
            return cls(DataType(ScalarType.INTEGER, nullable=False), value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("non-finite floats require explicit backend semantics")  # noqa: TRY003 # FIXME CoP
            return cls(DataType(ScalarType.FLOAT, nullable=False), value)
        if isinstance(value, decimal.Decimal):
            if not value.is_finite():
                raise ValueError(  # noqa: TRY003 # FIXME CoP
                    "non-finite decimals require explicit backend semantics"
                )
            sign, digits, exponent = value.as_tuple()
            del sign
            assert isinstance(exponent, int)
            scale = max(0, -exponent)
            precision = max(len(digits), scale)
            return cls(
                DataType(
                    ScalarType.DECIMAL,
                    nullable=False,
                    precision=precision,
                    scale=scale,
                ),
                str(value),
            )
        if isinstance(value, datetime.datetime):
            timezone = str(value.tzinfo) if value.tzinfo is not None else None
            return cls(
                DataType(ScalarType.TIMESTAMP, nullable=False, timezone=timezone),
                value.isoformat(),
            )
        if isinstance(value, datetime.date):
            return cls(DataType(ScalarType.DATE, nullable=False), value.isoformat())
        if isinstance(value, datetime.time):
            return cls(DataType(ScalarType.TIME, nullable=False), value.isoformat())
        if isinstance(value, bytes):
            return cls(
                DataType(ScalarType.BINARY, nullable=False),
                base64.b64encode(value).decode("ascii"),
            )
        if isinstance(value, str):
            return cls(DataType(ScalarType.STRING, nullable=False), value)
        raise TypeError(f"Unsupported scalar value: {type(value)!r}")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    data_type: DataType

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ColumnSchema.name must not be empty")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class RelationSchema:
    columns: tuple[ColumnSchema, ...]

    def __post_init__(self) -> None:
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("RelationSchema column names must be unique")  # noqa: TRY003 # FIXME CoP

    def column(self, name: str) -> ColumnSchema:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)


class MetricExpression:
    """Base type for engine-neutral metric expressions."""


class PredicateExpression:
    """Base type for engine-neutral row predicates."""


@dataclass(frozen=True)
class ColumnReference:
    name: str
    data_type: DataType | None = None
    relation: str | None = None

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
    value: ScalarValue | object

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", ScalarValue.from_python(self.value))


@dataclass(frozen=True)
class ColumnComparisonPredicate(PredicateExpression):
    left: ColumnReference
    operator: ComparisonOperator
    right: ColumnReference


@dataclass(frozen=True)
class BetweenPredicate(PredicateExpression):
    column: ColumnReference
    lower_bound: ScalarValue | object
    upper_bound: ScalarValue | object
    include_lower: bool = True
    include_upper: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "lower_bound", ScalarValue.from_python(self.lower_bound))
        object.__setattr__(self, "upper_bound", ScalarValue.from_python(self.upper_bound))


@dataclass(frozen=True)
class InSetPredicate(PredicateExpression):
    column: ColumnReference
    values: tuple[ScalarValue | object, ...]
    negated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "values",
            tuple(ScalarValue.from_python(value) for value in self.values),
        )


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


class AssertionValueExpression:
    """Base type for scalar values used by validation assertions."""


class AssertionExpression:
    """Base type for predicates evaluated over resolved measurements."""


@dataclass(frozen=True)
class MetricReference(AssertionValueExpression):
    metric_id: MetricConfigurationID


@dataclass(frozen=True)
class LiteralValue(AssertionValueExpression):
    value: ScalarValue | object

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", ScalarValue.from_python(self.value))


@dataclass(frozen=True)
class RatioValue(AssertionValueExpression):
    numerator: AssertionValueExpression
    denominator: AssertionValueExpression


@dataclass(frozen=True)
class ValueComparisonAssertion(AssertionExpression):
    left: AssertionValueExpression
    operator: ComparisonOperator
    right: AssertionValueExpression


@dataclass(frozen=True)
class ValueBetweenAssertion(AssertionExpression):
    value: AssertionValueExpression
    lower_bound: AssertionValueExpression
    upper_bound: AssertionValueExpression
    include_lower: bool = True
    include_upper: bool = True


@dataclass(frozen=True)
class NotAssertion(AssertionExpression):
    operand: AssertionExpression


@dataclass(frozen=True)
class AndAssertion(AssertionExpression):
    operands: tuple[AssertionExpression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2:  # noqa: PLR2004 # FIXME CoP
            raise ValueError("AndAssertion requires at least two operands")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class OrAssertion(AssertionExpression):
    operands: tuple[AssertionExpression, ...]

    def __post_init__(self) -> None:
        if len(self.operands) < 2:  # noqa: PLR2004 # FIXME CoP
            raise ValueError("OrAssertion requires at least two operands")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class AssertionSpec:
    """Success condition evaluated independently from metric computation."""

    id: str
    expression: AssertionExpression
    severity: str = "error"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("AssertionSpec.id must not be empty")  # noqa: TRY003 # FIXME CoP

    def evaluate(self, measurements: Mapping[MetricConfigurationID, object]) -> bool:
        return _evaluate_assertion(self.expression, measurements)


def _scalar_python_value(value: object) -> object:
    if not isinstance(value, ScalarValue):
        raise TypeError(f"Expected ScalarValue, got {type(value)!r}")  # noqa: TRY003 # FIXME CoP
    if value.data_type.kind is ScalarType.DECIMAL:
        return decimal.Decimal(str(value.value))
    return value.value


def _evaluate_assertion_value(
    expression: AssertionValueExpression,
    measurements: Mapping[MetricConfigurationID, object],
) -> object:
    if isinstance(expression, MetricReference):
        return measurements[expression.metric_id]
    if isinstance(expression, LiteralValue):
        return _scalar_python_value(expression.value)
    if isinstance(expression, RatioValue):
        numerator = _evaluate_assertion_value(expression.numerator, measurements)
        denominator = _evaluate_assertion_value(expression.denominator, measurements)
        if denominator == 0:
            raise ZeroDivisionError(  # noqa: TRY003 # FIXME CoP
                "validation assertion denominator is zero"
            )
        return numerator / denominator  # type: ignore[operator]
    raise TypeError(f"Unsupported assertion value: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP


def _evaluate_assertion(
    expression: AssertionExpression,
    measurements: Mapping[MetricConfigurationID, object],
) -> bool:
    if isinstance(expression, ValueComparisonAssertion):
        left = _evaluate_assertion_value(expression.left, measurements)
        right = _evaluate_assertion_value(expression.right, measurements)
        left, right = _normalize_numeric_comparison(left, right)
        operations = {
            ComparisonOperator.EQUAL: lambda: left == right,
            ComparisonOperator.NOT_EQUAL: lambda: left != right,
            ComparisonOperator.LESS_THAN: lambda: left < right,
            ComparisonOperator.LESS_THAN_OR_EQUAL: lambda: left <= right,
            ComparisonOperator.GREATER_THAN: lambda: left > right,
            ComparisonOperator.GREATER_THAN_OR_EQUAL: lambda: left >= right,
        }
        return bool(operations[expression.operator]())
    if isinstance(expression, ValueBetweenAssertion):
        value = _evaluate_assertion_value(expression.value, measurements)
        lower = _evaluate_assertion_value(expression.lower_bound, measurements)
        upper = _evaluate_assertion_value(expression.upper_bound, measurements)
        value, lower = _normalize_numeric_comparison(value, lower)
        value, upper = _normalize_numeric_comparison(value, upper)
        lower_matches = value >= lower if expression.include_lower else value > lower
        upper_matches = value <= upper if expression.include_upper else value < upper
        return bool(lower_matches and upper_matches)
    if isinstance(expression, NotAssertion):
        return not _evaluate_assertion(expression.operand, measurements)
    if isinstance(expression, AndAssertion):
        return all(_evaluate_assertion(operand, measurements) for operand in expression.operands)
    if isinstance(expression, OrAssertion):
        return any(_evaluate_assertion(operand, measurements) for operand in expression.operands)
    raise TypeError(f"Unsupported assertion expression: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP


def _normalize_numeric_comparison(left: object, right: object) -> tuple[Any, Any]:
    """Avoid binary-float surprises when an assertion includes an exact decimal."""
    if isinstance(left, decimal.Decimal) or isinstance(right, decimal.Decimal):
        if isinstance(left, (int, float, decimal.Decimal)) and isinstance(
            right, (int, float, decimal.Decimal)
        ):
            return decimal.Decimal(str(left)), decimal.Decimal(str(right))
    return cast("Any", left), cast("Any", right)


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
class EvidenceRequest:
    """Diagnostic evidence required from physical execution."""

    detail: ResultDetailLevel = ResultDetailLevel.BASIC
    partial_unexpected_count: int | None = None
    unexpected_index_columns: tuple[str, ...] = ()
    return_unexpected_index_query: bool = False

    @classmethod
    def from_value_kwargs(cls, value_kwargs: dict | IDDict | None) -> EvidenceRequest:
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

    @property
    def requires_unexpected_rows(self) -> bool:
        return self.detail in (ResultDetailLevel.SUMMARY, ResultDetailLevel.COMPLETE)


# Compatibility name for the initial spike API.
MetricResultSpec = EvidenceRequest


@dataclass(frozen=True)
class ValidationMetric:
    """Logical metric independent of transport and SQL dialect."""

    metric_id: MetricConfigurationID
    domain: MetricDomain
    expression: MetricExpression
    evidence: EvidenceRequest

    @property
    def result(self) -> EvidenceRequest:
        """Compatibility alias for the original spike field name."""
        return self.evidence


@dataclass(frozen=True)
class ValidationPlan:
    """Engine-neutral logical plan adapted from GX metric configurations."""

    FORMAT_VERSION: ClassVar[int] = 1

    metrics: tuple[ValidationMetric, ...]
    assertions: tuple[AssertionSpec, ...] = ()
    input_schema: RelationSchema | None = None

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
                    evidence=EvidenceRequest.from_value_kwargs(configuration.metric_value_kwargs),
                )
            )
        return cls(metrics=tuple(metrics))

    def evaluate_assertions(
        self,
        measurements: Mapping[MetricConfigurationID, object],
    ) -> dict[str, bool]:
        return {assertion.id: assertion.evaluate(measurements) for assertion in self.assertions}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "great_expectations.validation_plan",
            "version": self.FORMAT_VERSION,
            "plan": _encode_plan_value(self),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ValidationPlan:
        if value.get("format") != "great_expectations.validation_plan":
            raise ValueError("not a Great Expectations ValidationPlan")  # noqa: TRY003 # FIXME CoP
        if value.get("version") != cls.FORMAT_VERSION:
            raise ValueError(f"unsupported ValidationPlan version: {value.get('version')!r}")  # noqa: TRY003 # FIXME CoP
        decoded = _decode_plan_value(value["plan"])
        if not isinstance(decoded, cls):
            raise TypeError("serialized plan did not contain a ValidationPlan")  # noqa: TRY003 # FIXME CoP
        return decoded

    @classmethod
    def from_json(cls, value: str) -> ValidationPlan:
        decoded = json.loads(value)
        if not isinstance(decoded, dict):
            raise TypeError("serialized ValidationPlan must be a JSON object")  # noqa: TRY003 # FIXME CoP
        return cls.from_dict(decoded)

    def explain(self) -> str:
        lines = [
            f"ValidationPlan v{self.FORMAT_VERSION}",
            f"  metrics: {len(self.metrics)}",
            f"  assertions: {len(self.assertions)}",
            f"  domains: {len(self.domains)}",
        ]
        for index, metric in enumerate(self.metrics):
            lines.append(
                f"  metric[{index}]: {metric.metric_id.metric_name} = "
                f"{_describe_expression(metric.expression)} "
                f"evidence={metric.evidence.detail.value}"
            )
        for assertion in self.assertions:
            lines.append(
                f"  assertion[{assertion.id}]: {_describe_assertion(assertion.expression)}"
            )
        return "\n".join(lines)


def _plan_types() -> dict[str, type]:
    return {
        cls.__name__: cls
        for cls in (
            DataType,
            ScalarValue,
            ColumnSchema,
            RelationSchema,
            ColumnReference,
            AggregateMetricExpression,
            ConditionalCountMetricExpression,
            BooleanPredicate,
            NullPredicate,
            ComparisonPredicate,
            ColumnComparisonPredicate,
            BetweenPredicate,
            InSetPredicate,
            RegexPredicate,
            NotPredicate,
            AndPredicate,
            OrPredicate,
            MetricReference,
            LiteralValue,
            RatioValue,
            ValueComparisonAssertion,
            ValueBetweenAssertion,
            NotAssertion,
            AndAssertion,
            OrAssertion,
            AssertionSpec,
            MetricDomain,
            EvidenceRequest,
            ValidationMetric,
            ValidationPlan,
        )
    }


def _plan_enums() -> dict[str, type[Enum]]:
    return {
        enum.__name__: enum
        for enum in (AggregateFunction, ComparisonOperator, ResultDetailLevel, ScalarType)
    }


def _encode_plan_value(value: Any) -> Any:  # noqa: C901, PLR0911 # FIXME CoP
    from great_expectations.validator.metric_configuration import MetricConfigurationID

    if isinstance(value, Enum):
        return {"$enum": type(value).__name__, "value": value.value}
    if isinstance(value, MetricConfigurationID):
        return {
            "$metric_id": [
                value.metric_name,
                _encode_plan_value(value.metric_domain_kwargs_id),
                _encode_plan_value(value.metric_value_kwargs_id),
            ]
        }
    if isinstance(value, IDDict):
        return {"$iddict": {key: _encode_plan_value(item) for key, item in value.items()}}
    if is_dataclass(value):
        return {
            "$type": type(value).__name__,
            "fields": {
                field.name: _encode_plan_value(getattr(value, field.name))
                for field in fields(value)
            },
        }
    if isinstance(value, tuple):
        return {"$tuple": [_encode_plan_value(item) for item in value]}
    if isinstance(value, list):
        return [_encode_plan_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode_plan_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"ValidationPlan value is not serializable: {type(value)!r}")  # noqa: TRY003 # FIXME CoP


def _decode_plan_value(value: Any) -> Any:  # noqa: C901, PLR0911 # FIXME CoP
    from great_expectations.validator.metric_configuration import MetricConfigurationID

    if isinstance(value, list):
        return [_decode_plan_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$enum" in value:
        enum_type = _plan_enums().get(value["$enum"])
        if enum_type is None:
            raise ValueError(f"unknown ValidationPlan enum: {value['$enum']!r}")  # noqa: TRY003 # FIXME CoP
        return enum_type(value["value"])
    if "$metric_id" in value:
        metric_id = value["$metric_id"]
        return MetricConfigurationID(
            metric_id[0],
            _decode_plan_value(metric_id[1]),
            _decode_plan_value(metric_id[2]),
        )
    if "$iddict" in value:
        return IDDict({key: _decode_plan_value(item) for key, item in value["$iddict"].items()})
    if "$tuple" in value:
        return tuple(_decode_plan_value(item) for item in value["$tuple"])
    if "$type" in value:
        node_type = _plan_types().get(value["$type"])
        if node_type is None:
            raise ValueError(f"unknown ValidationPlan node: {value['$type']!r}")  # noqa: TRY003 # FIXME CoP
        kwargs = {key: _decode_plan_value(item) for key, item in value["fields"].items()}
        return node_type(**kwargs)
    return {key: _decode_plan_value(item) for key, item in value.items()}


def _describe_scalar(value: object) -> str:
    if not isinstance(value, ScalarValue):
        raise TypeError(f"Expected ScalarValue, got {type(value)!r}")  # noqa: TRY003 # FIXME CoP
    return repr(_scalar_python_value(value))


def _describe_predicate(  # noqa: C901, PLR0911 # FIXME CoP
    predicate: PredicateExpression,
) -> str:
    if isinstance(predicate, BooleanPredicate):
        return str(predicate.value)
    if isinstance(predicate, NullPredicate):
        return f"{predicate.column.name} IS {'NULL' if predicate.is_null else 'NOT NULL'}"
    if isinstance(predicate, ComparisonPredicate):
        return (
            f"{predicate.column.name} {predicate.operator.value} "
            f"{_describe_scalar(predicate.value)}"
        )
    if isinstance(predicate, ColumnComparisonPredicate):
        return f"{predicate.left.name} {predicate.operator.value} {predicate.right.name}"
    if isinstance(predicate, BetweenPredicate):
        return (
            f"{predicate.column.name} BETWEEN {_describe_scalar(predicate.lower_bound)} "
            f"AND {_describe_scalar(predicate.upper_bound)}"
        )
    if isinstance(predicate, InSetPredicate):
        values = ", ".join(_describe_scalar(value) for value in predicate.values)
        return f"{predicate.column.name} {'NOT ' if predicate.negated else ''}IN ({values})"
    if isinstance(predicate, RegexPredicate):
        return (
            f"{predicate.column.name} "
            f"{'NOT ' if predicate.negated else ''}MATCHES {predicate.pattern!r}"
        )
    if isinstance(predicate, NotPredicate):
        return f"NOT ({_describe_predicate(predicate.operand)})"
    if isinstance(predicate, (AndPredicate, OrPredicate)):
        joiner = " AND " if isinstance(predicate, AndPredicate) else " OR "
        return joiner.join(f"({_describe_predicate(item)})" for item in predicate.operands)
    raise TypeError(f"Unsupported predicate expression: {type(predicate)!r}")  # noqa: TRY003 # FIXME CoP


def _describe_expression(expression: MetricExpression) -> str:
    if isinstance(expression, AggregateMetricExpression):
        column = "*" if expression.column is None else expression.column.name
        distinct = "DISTINCT " if expression.distinct else ""
        return f"{expression.function.value}({distinct}{column})"
    if isinstance(expression, ConditionalCountMetricExpression):
        return f"count_if({_describe_predicate(expression.predicate)})"
    raise TypeError(f"Unsupported metric expression: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP


def _describe_assertion_value(expression: AssertionValueExpression) -> str:
    if isinstance(expression, MetricReference):
        return expression.metric_id.metric_name
    if isinstance(expression, LiteralValue):
        return _describe_scalar(expression.value)
    if isinstance(expression, RatioValue):
        return (
            f"({_describe_assertion_value(expression.numerator)} / "
            f"{_describe_assertion_value(expression.denominator)})"
        )
    raise TypeError(f"Unsupported assertion value: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP


def _describe_assertion(expression: AssertionExpression) -> str:
    if isinstance(expression, ValueComparisonAssertion):
        return (
            f"{_describe_assertion_value(expression.left)} {expression.operator.value} "
            f"{_describe_assertion_value(expression.right)}"
        )
    if isinstance(expression, ValueBetweenAssertion):
        return (
            f"{_describe_assertion_value(expression.value)} BETWEEN "
            f"{_describe_assertion_value(expression.lower_bound)} AND "
            f"{_describe_assertion_value(expression.upper_bound)}"
        )
    if isinstance(expression, NotAssertion):
        return f"NOT ({_describe_assertion(expression.operand)})"
    if isinstance(expression, (AndAssertion, OrAssertion)):
        joiner = " AND " if isinstance(expression, AndAssertion) else " OR "
        return joiner.join(f"({_describe_assertion(item)})" for item in expression.operands)
    raise TypeError(f"Unsupported assertion expression: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP


@dataclass(frozen=True)
class CompilerCapabilities:
    """Operations a compiler can lower without backend-specific fallback."""

    name: str
    aggregate_functions: frozenset[AggregateFunction]
    predicate_nodes: frozenset[str]
    supports_distinct: bool = True

    def unsupported(self, expression: MetricExpression) -> tuple[str, ...]:
        missing: list[str] = []
        if isinstance(expression, AggregateMetricExpression):
            if expression.function not in self.aggregate_functions:
                missing.append(f"aggregate:{expression.function.value}")
            if expression.distinct and not self.supports_distinct:
                missing.append("aggregate:distinct")
        elif isinstance(expression, ConditionalCountMetricExpression):
            self._collect_unsupported_predicates(expression.predicate, missing)
        else:
            missing.append(f"metric:{type(expression).__name__}")
        return tuple(missing)

    def require(self, expression: MetricExpression) -> None:
        missing = self.unsupported(expression)
        if missing:
            raise NotImplementedError(f"{self.name} cannot compile: {', '.join(missing)}")

    def _collect_unsupported_predicates(
        self,
        predicate: PredicateExpression,
        missing: list[str],
    ) -> None:
        name = type(predicate).__name__
        if name not in self.predicate_nodes:
            missing.append(f"predicate:{name}")
        if isinstance(predicate, NotPredicate):
            self._collect_unsupported_predicates(predicate.operand, missing)
        elif isinstance(predicate, (AndPredicate, OrPredicate)):
            for operand in predicate.operands:
                self._collect_unsupported_predicates(operand, missing)


@dataclass(frozen=True)
class PlannedMetric:
    metric_id: MetricConfigurationID
    expression: MetricExpression
    evidence: EvidenceRequest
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

    def explain(self) -> str:
        lines = [
            "MetricExecutionPlan",
            f"  logical metrics: {self.logical_metric_count}",
            f"  physical queries: {self.physical_query_count}",
            f"  scans avoided: {self.scans_avoided}",
        ]
        for index, query in enumerate(self.queries):
            lines.append(f"  query[{index}]: {len(query.metrics)} metrics")
            for metric in query.metrics:
                lines.append(
                    f"    {metric.alias}: {_describe_expression(metric.expression)} "
                    f"evidence={metric.evidence.detail.value}"
                )
        return "\n".join(lines)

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
                    evidence=metric.evidence,
                    alias=f"m{len(metrics)}",
                )
            )

        return cls(
            queries=tuple(
                FusedMetricQuery(domain=domains[domain_id], metrics=tuple(metrics))
                for domain_id, metrics in grouped_metrics.items()
            )
        )
