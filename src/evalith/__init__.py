"""Evalith — independent LLM inference gain evaluator and correctness gatekeeper."""

from evalith.schema import (
    EVALITH_VERSION,
    BootstrapInterval,
    ColdJitFinding,
    ComparisonVerdict,
    DeployProfileSpec,
    EngineFingerprint,
    GateCaseResult,
    GateSuiteResult,
    LogprobDriftResult,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    ScenarioSpec,
    SuiteSpec,
    VerdictStatus,
)

__version__ = EVALITH_VERSION

from evalith.analyze import AnalysisReportV1, analyze_ledger, load_ledger, render_analysis_markdown
from evalith.funnel import FunnelResultV1, bootstrap_gain_ci, run_multi_fidelity_funnel
from evalith.gdrive_sync import GDriveArchiveSync, GDriveSyncReport
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    capture_logprob_fingerprint,
    compare_logprob_fingerprints,
)

__all__ = [
    "__version__",
    "AnalysisReportV1",
    "BootstrapInterval",
    "ColdJitFinding",
    "ComparisonVerdict",
    "DeployProfileSpec",
    "EngineFingerprint",
    "FunnelResultV1",
    "GateCaseResult",
    "GateSuiteResult",
    "GDriveArchiveSync",
    "GDriveSyncReport",
    "LogprobDriftResult",
    "LogprobFingerprintV1",
    "ReceiptV1",
    "RegressionPolicy",
    "ScenarioMetrics",
    "ScenarioSpec",
    "SuiteSpec",
    "VerdictStatus",
    "analyze_ledger",
    "bootstrap_gain_ci",
    "capture_logprob_fingerprint",
    "compare_logprob_fingerprints",
    "load_ledger",
    "render_analysis_markdown",
    "run_multi_fidelity_funnel",
]
