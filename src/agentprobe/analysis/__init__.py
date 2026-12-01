"""Failure analysis, taxonomy classification, and run comparison utilities."""

from agentprobe.analysis.compare import (
    CaseComparison,
    CaseTransitionType,
    FailureTypeDelta,
    MetricDelta,
    RegressionVerdict,
    RunComparison,
    RunNotFoundError,
    compare_run_ids,
    compare_runs,
    format_comparison_report,
)
from agentprobe.analysis.taxonomy import (
    FailureClassification,
    FailureType,
    RankedFailureItem,
    build_ranked_failure_summary,
    classify_failure,
    format_ranked_failure_table,
)

__all__ = [
    "CaseComparison",
    "CaseTransitionType",
    "FailureClassification",
    "FailureType",
    "FailureTypeDelta",
    "MetricDelta",
    "RankedFailureItem",
    "RegressionVerdict",
    "RunComparison",
    "RunNotFoundError",
    "build_ranked_failure_summary",
    "classify_failure",
    "compare_run_ids",
    "compare_runs",
    "format_comparison_report",
    "format_ranked_failure_table",
]
