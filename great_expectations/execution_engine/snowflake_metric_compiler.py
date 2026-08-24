from __future__ import annotations

from great_expectations.execution_engine.duckdb_sql_utils import (
    quote_ident,
    sql_literal,
    sql_literal_list,
)
from great_expectations.execution_engine.metric_execution_plan import (
    AggregateFunction,
    AggregateMetricExpression,
    AndPredicate,
    BetweenPredicate,
    BooleanPredicate,
    ColumnComparisonPredicate,
    ComparisonPredicate,
    CompilerCapabilities,
    ConditionalCountMetricExpression,
    InSetPredicate,
    MetricExpression,
    NotPredicate,
    NullPredicate,
    OrPredicate,
    PredicateExpression,
    RegexPredicate,
)


class SnowflakeMetricCompiler:
    """Compile engine-neutral metric expressions into Snowflake SQL."""

    capabilities = CompilerCapabilities(
        name="snowflake",
        aggregate_functions=frozenset(AggregateFunction),
        predicate_nodes=frozenset(
            {
                "BooleanPredicate",
                "NullPredicate",
                "ComparisonPredicate",
                "ColumnComparisonPredicate",
                "BetweenPredicate",
                "InSetPredicate",
                "RegexPredicate",
                "NotPredicate",
                "AndPredicate",
                "OrPredicate",
            }
        ),
    )

    _FUNCTION_NAMES = {
        AggregateFunction.COUNT: "COUNT",
        AggregateFunction.MIN: "MIN",
        AggregateFunction.MAX: "MAX",
        AggregateFunction.SUM: "SUM",
        AggregateFunction.MEAN: "AVG",
        AggregateFunction.MEDIAN: "MEDIAN",
        AggregateFunction.STANDARD_DEVIATION_SAMPLE: "STDDEV_SAMP",
    }

    def compile(self, expression: MetricExpression) -> str:
        self.capabilities.require(expression)
        if isinstance(expression, AggregateMetricExpression):
            return self._compile_aggregate(expression)
        if isinstance(expression, ConditionalCountMetricExpression):
            predicate = self.compile_predicate(expression.predicate)
            return f"COUNT_IF({predicate})"
        raise TypeError(f"Unsupported metric expression: {type(expression)!r}")  # noqa: TRY003 # FIXME CoP

    def compile_predicate(  # noqa: C901, PLR0911 # FIXME CoP
        self, predicate: PredicateExpression
    ) -> str:
        if isinstance(predicate, BooleanPredicate):
            return "TRUE" if predicate.value else "FALSE"
        if isinstance(predicate, NullPredicate):
            column = quote_ident(predicate.column.name)
            return f"{column} IS NULL" if predicate.is_null else f"{column} IS NOT NULL"
        if isinstance(predicate, ComparisonPredicate):
            return (
                f"{quote_ident(predicate.column.name)} {predicate.operator.value} "
                f"{sql_literal(predicate.value, dialect='snowflake')}"
            )
        if isinstance(predicate, ColumnComparisonPredicate):
            return (
                f"{quote_ident(predicate.left.name)} {predicate.operator.value} "
                f"{quote_ident(predicate.right.name)}"
            )
        if isinstance(predicate, BetweenPredicate):
            lower_operator = ">=" if predicate.include_lower else ">"
            upper_operator = "<=" if predicate.include_upper else "<"
            column = quote_ident(predicate.column.name)
            lower = sql_literal(predicate.lower_bound, dialect="snowflake")
            upper = sql_literal(predicate.upper_bound, dialect="snowflake")
            return f"({column} {lower_operator} {lower}) AND ({column} {upper_operator} {upper})"
        if isinstance(predicate, InSetPredicate):
            operator = "NOT IN" if predicate.negated else "IN"
            return (
                f"{quote_ident(predicate.column.name)} {operator} "
                f"{sql_literal_list(predicate.values, dialect='snowflake')}"
            )
        if isinstance(predicate, RegexPredicate):
            expression = (
                f"REGEXP_LIKE({quote_ident(predicate.column.name)}, "
                f"{sql_literal(predicate.pattern, dialect='snowflake')})"
            )
            return f"NOT {expression}" if predicate.negated else expression
        if isinstance(predicate, NotPredicate):
            return f"NOT ({self.compile_predicate(predicate.operand)})"
        if isinstance(predicate, AndPredicate):
            return " AND ".join(
                f"({self.compile_predicate(operand)})" for operand in predicate.operands
            )
        if isinstance(predicate, OrPredicate):
            return " OR ".join(
                f"({self.compile_predicate(operand)})" for operand in predicate.operands
            )
        raise TypeError(f"Unsupported predicate expression: {type(predicate)!r}")  # noqa: TRY003 # FIXME CoP

    def _compile_aggregate(self, expression: AggregateMetricExpression) -> str:
        function_name = self._FUNCTION_NAMES[expression.function]
        if expression.column is None:
            argument = "*"
        else:
            argument = quote_ident(expression.column.name)
            if expression.distinct:
                argument = f"DISTINCT {argument}"
        return f"{function_name}({argument})"
