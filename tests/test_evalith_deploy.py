"""Tests for safe remote sandbox GPU selection, overlay command building, and built-in suites."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalith.deploy import (
    RemoteHostConfig,
    build_docker_run_cmd,
    build_ssh_tunnel_cmd,
    parse_occupied_gpu_ids,
    select_free_gpus,
)
from evalith.privacy import find_privacy_violations
from evalith.suites import list_builtin_suites, load_deploy_profile, load_suite


def test_parse_occupied_and_select_free_gpus() -> None:
    env_blob = """
    PATH=/usr/local/bin
    CUDA_VISIBLE_DEVICES=8,9,10,11
    NVIDIA_VISIBLE_DEVICES=12,13
    HGGC_VISIBLE_DEVICES=14,15
    CUDA_VISIBLE_DEVICES=none
    """
    occupied = parse_occupied_gpu_ids(env_blob)
    assert occupied == {8, 9, 10, 11, 12, 13, 14, 15}

    picked2 = select_free_gpus(total_gpus=16, occupied_gpus=occupied, needed=2)
    assert picked2 == [0, 1]

    picked4 = select_free_gpus(
        total_gpus=16, occupied_gpus=occupied | {0, 1}, needed=4, allowed_gpu_ids=list(range(8))
    )
    assert picked4 == [2, 3, 4, 5]

    with pytest.raises(RuntimeError, match="Insufficient free GPUs"):
        select_free_gpus(total_gpus=16, occupied_gpus=occupied | {0, 1, 2, 3, 4, 5}, needed=4)


def test_builtin_suites_and_deploy_templates_are_valid_and_sanitized() -> None:
    suites = list_builtin_suites()
    assert "qwen4_plan1_plan2" in suites
    assert "quick_smoke" in suites

    s = load_suite("qwen4_plan1_plan2")
    assert len(s.gates) == 7
    assert len(s.scenarios) == 10
    assert any(sc.arrival_rate_rps == 11.25 for sc in s.scenarios)
    assert any(sc.cold_jit_check for sc in s.scenarios)

    repo_root = Path(__file__).resolve().parents[1]
    templates = sorted((repo_root / "profiles" / "templates").glob("*.yaml"))
    assert len(templates) >= 2
    for tpl in templates:
        assert find_privacy_violations(tpl.read_text(encoding="utf-8")) == []
        prof = load_deploy_profile(tpl)
        cmd = build_docker_run_cmd(
            prof,
            container_name="evalith-test01",
            gpu_ids=list(range(prof.tp_size)),
            remote_overlay_dir="/tmp/evalith_test01_overlay",
            remote_cache_dir="/tmp/evalith_test01_cache",
            overlay_rel_paths=["worker/zstep_worker/models/qwen4_exp_sail.py"],
        )
        assert "CUDA_VISIBLE_DEVICES=" + ",".join(str(i) for i in range(prof.tp_size)) in cmd
        assert "TRITON_CACHE_DIR=/tmp/evalith_cache/triton_cache_dir" in cmd
        assert (
            "/tmp/evalith_test01_overlay/worker/zstep_worker/models/qwen4_exp_sail.py:"
            "/opt/zstep/worker/zstep_worker/models/qwen4_exp_sail.py:ro"
        ) in cmd


def test_tracked_repo_files_have_zero_privacy_violations() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for path in list((repo_root / "src").rglob("*.py")) + list((repo_root / "src").rglob("*.json")):
        assert find_privacy_violations(path.read_text(encoding="utf-8")) == [], str(path)


def test_baselines_directory_is_scrubbed_and_schema_valid() -> None:
    from evalith.logprob_probe import LogprobFingerprintV1
    from evalith.schema import ReceiptV1

    repo_root = Path(__file__).resolve().parents[1]
    baselines_dir = repo_root / "baselines"
    assert baselines_dir.is_dir(), "baselines/ directory must exist"

    tracked_files = sorted(
        p for p in baselines_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )
    json_files = [p for p in tracked_files if p.suffix.lower() == ".json"]
    assert len(json_files) >= 1, "baselines/ must include at least one official ReceiptV1 JSON"

    for path in tracked_files:
        text = path.read_text(encoding="utf-8")
        violations = find_privacy_violations(text)
        assert violations == [], f"Privacy violation in baseline artifact {path}: {violations}"

    for jpath in json_files:
        raw = jpath.read_text(encoding="utf-8")
        try:
            rec = ReceiptV1.model_validate_json(raw)
            assert rec.schema_version == "evalith.receipt.v1"
        except Exception:
            fp = LogprobFingerprintV1.model_validate_json(raw)
            assert fp.schema_version == "evalith.logprob_fp.v1"


def test_cli_suites_and_scrub_check_commands() -> None:
    from typer.testing import CliRunner

    from evalith.cli import app

    runner = CliRunner()
    res_suites = runner.invoke(app, ["suites"])
    assert res_suites.exit_code == 0, res_suites.output
    assert "qwen4_plan1_plan2" in res_suites.output
    assert "quick_smoke" in res_suites.output

    repo_root = Path(__file__).resolve().parents[1]
    res_scrub = runner.invoke(
        app,
        [
            "scrub-check",
            str(repo_root / "README.md"),
            str(repo_root / "AGENTS.md"),
            str(repo_root / "skills" / "evalith" / "SKILL.md"),
            str(repo_root / "profiles" / "templates" / "ppu_zw810e_qwen4_tp2.yaml"),
            str(repo_root / "profiles" / "templates" / "ppu_zw810e_qwen4_tp4.yaml"),
            str(repo_root / "profiles" / "templates" / "sm120_rtx5090_qwen4_fp8_tp2.yaml"),
        ],
    )
    assert res_scrub.exit_code == 0, res_scrub.output
    assert "Privacy scan clean" in res_scrub.output


def test_sm120_docker_gpus_and_ssh_tunnel_cmd() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prof = load_deploy_profile(
        repo_root / "profiles" / "templates" / "sm120_rtx5090_qwen4_fp8_tp2.yaml"
    )
    assert prof.docker_gpus is True
    cmd = build_docker_run_cmd(
        prof,
        container_name="evalith-sm120",
        gpu_ids=[2, 3],
        remote_overlay_dir="/tmp/evalith_sm120_overlay",
        remote_cache_dir="/tmp/evalith_sm120_cache",
        overlay_rel_paths=[],
    )
    gpu_flag_idx = cmd.index("--gpus")
    assert cmd[gpu_flag_idx + 1] == "device=2,3"
    assert "CUDA_VISIBLE_DEVICES=2,3" in cmd

    tunnel = build_ssh_tunnel_cmd(
        RemoteHostConfig(host="gpu.example.invalid", user="bench", port=60001),
        local_port=28192,
        remote_port=18192,
    )
    assert "-N" in tunnel
    assert "ExitOnForwardFailure=yes" in tunnel
    assert "127.0.0.1:28192:127.0.0.1:18192" in tunnel
    assert "60001" in tunnel
    assert tunnel[-1] == "bench@gpu.example.invalid"


@pytest.mark.parametrize("inventory", [
    "NVIDIA_VISIBLE_DEVICES=all",
    "CUDA_VISIBLE_DEVICES=GPU-unknown",
    'requests=[{"Count":-1,"DeviceIDs":null}]',
    'requests=[{"Count":2,"DeviceIDs":[]}]',
])
def test_unresolved_or_all_devices_are_unavailable(inventory: str) -> None:
    from evalith.deploy import occupied_from_inventory

    assert occupied_from_inventory(inventory, 8) == set(range(8))


def test_docker_ids_and_environment_are_combined() -> None:
    from evalith.deploy import occupied_from_inventory

    assert occupied_from_inventory(
        'requests=[{"DeviceIDs":["1","3"]}]\nCUDA_VISIBLE_DEVICES=2', 4
    ) == {1, 2, 3}
