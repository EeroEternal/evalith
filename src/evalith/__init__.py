"""Evalith — independent LLM inference gain evaluator and correctness gatekeeper."""

from evalith.schema import (
    EVALITH_VERSION,
    AgentTraceGoodputMetrics,
    AgentTraceSloSpec,
    BaselineDriftAssessment,
    BootstrapInterval,
    ColdJitFinding,
    ComparisonVerdict,
    DeployProfileSpec,
    EngineFingerprint,
    GateCaseResult,
    GateSuiteResult,
    LogprobDriftResult,
    NoiseCalibrationV1,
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
from evalith.compare import (
    detect_receipt_baseline_drift,
    detect_systematic_baseline_drift,
    detect_telemetry_anomalies,
)
from evalith.funnel import FunnelResultV1, bootstrap_gain_ci, run_multi_fidelity_funnel
from evalith.gdrive_sync import GDriveArchiveSync, GDriveSyncReport
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    calibrate_incumbent_noise_floor,
    capture_logprob_fingerprint,
    capture_teacher_forced_logprob_fingerprint,
    compare_logprob_fingerprints,
    compute_noise_calibration,
    is_control_plane_only_change,
)

__all__ = [
    "__version__",
    "AgentTraceGoodputMetrics",
    "AgentTraceSloSpec",
    "AgentTurnSpec",
    "AnalysisReportV1",
    "BaselineDriftAssessment",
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
    "NoiseCalibrationV1",
    "ReceiptV1",
    "RegressionPolicy",
    "ScenarioMetrics",
    "ScenarioSpec",
    "SuiteSpec",
    "TelemetryAnomaly",
    "VerdictStatus",
    "analyze_ledger",
    "bootstrap_gain_ci",
    "calibrate_incumbent_noise_floor",
    "capture_logprob_fingerprint",
    "capture_teacher_forced_logprob_fingerprint",
    "compare_logprob_fingerprints",
    "compute_agent_trace_goodput",
    "compute_noise_calibration",
    "detect_receipt_baseline_drift",
    "detect_systematic_baseline_drift",
    "detect_telemetry_anomalies",
    "is_control_plane_only_change",
    "load_ledger",
    "render_analysis_markdown",
    "run_agent_trace_suite",
    "run_multi_fidelity_funnel",
    "synthesize_agent_trace",
]
