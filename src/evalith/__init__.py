"""Evalith — independent LLM inference gain evaluator and correctness gatekeeper."""

from evalith.schema import (
    EVALITH_VERSION,
    AgentTraceGoodputMetrics,
    AgentTraceSloSpec,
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
    TelemetryAnomaly,
    VerdictStatus,
)

__version__ = EVALITH_VERSION

from evalith.agent_trace import (
    AgentTurnSpec,
    compute_agent_trace_goodput,
    run_agent_trace_suite,
    synthesize_agent_trace,
)
from evalith.analyze import (
    AnalysisReportV1,
    DecodeStallAlert,
    analyze_ledger,
    load_ledger,
    render_analysis_markdown,
)
from evalith.compare import detect_telemetry_anomalies
from evalith.funnel import FunnelResultV1, bootstrap_gain_ci, run_multi_fidelity_funnel
from evalith.gdrive_sync import GDriveArchiveSync, GDriveSyncReport
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    capture_logprob_fingerprint,
    capture_teacher_forced_logprob_fingerprint,
    compare_logprob_fingerprints,
)

__all__ = [
    "__version__",
    "AgentTraceGoodputMetrics",
    "AgentTraceSloSpec",
    "AgentTurnSpec",
    "AnalysisReportV1",
    "BootstrapInterval",
    "ColdJitFinding",
    "ComparisonVerdict",
    "DecodeStallAlert",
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
    "TelemetryAnomaly",
    "VerdictStatus",
    "analyze_ledger",
    "bootstrap_gain_ci",
    "capture_logprob_fingerprint",
    "capture_teacher_forced_logprob_fingerprint",
    "compare_logprob_fingerprints",
    "compute_agent_trace_goodput",
    "detect_telemetry_anomalies",
    "load_ledger",
    "render_analysis_markdown",
    "run_agent_trace_suite",
    "run_multi_fidelity_funnel",
    "synthesize_agent_trace",
]
