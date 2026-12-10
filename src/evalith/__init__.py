"""Evalith — independent LLM inference gain evaluator and correctness gatekeeper."""

from evalith.schema import (
    ColdJitFinding,
    ComparisonVerdict,
    DeployProfileSpec,
    EngineFingerprint,
    GateCaseResult,
    GateSuiteResult,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    ScenarioSpec,
    SuiteSpec,
    VerdictStatus,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ColdJitFinding",
    "ComparisonVerdict",
    "DeployProfileSpec",
    "EngineFingerprint",
    "GateCaseResult",
    "GateSuiteResult",
    "ReceiptV1",
    "RegressionPolicy",
    "ScenarioMetrics",
    "ScenarioSpec",
    "SuiteSpec",
    "VerdictStatus",
]
