from __future__ import annotations

from pathlib import Path

import yaml

from evalith.deploy import build_docker_run_cmd, parse_occupied_gpu_ids
from evalith.schema import DeployProfileSpec


def test_parse_occupied_gpu_ids_includes_ascend_rt_visible_devices() -> None:
    env_dump = "\n".join(
        [
            "PATH=/usr/local/bin:/usr/bin",
            "ASCEND_RT_VISIBLE_DEVICES=2,3",
            "CUDA_VISIBLE_DEVICES=none",
        ]
    )
    assert parse_occupied_gpu_ids(env_dump) == {2, 3}


def test_build_docker_run_cmd_emits_ascend_env_and_extra_mounts() -> None:
    profile = DeployProfileSpec(
        profile_id="ascend_950pr_test",
        engine="zstep",
        hardware="huawei-ascend-950pr",
        model="Qwen/Qwen4-35B-A3B",
        tp_size=2,
        total_host_gpus=8,
        docker_image="quay.io/ascend/vllm-ascend:v0.32.0rc1-a5",
        docker_gpus=False,
        model_host_dir="/path/to/model",
        extra_mounts=[
            "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
            "/usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro",
        ],
    )
    cmd = build_docker_run_cmd(
        profile,
        container_name="evalith-ascend-test",
        gpu_ids=[0, 1],
        remote_overlay_dir="/tmp/ov",
        remote_cache_dir="/tmp/cache",
        overlay_rel_paths=[],
    )
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1" in cmd
    assert "--gpus" not in cmd
    assert "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro" in cmd
    assert "/usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro" in cmd


def test_ascend_950pr_templates_validate() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("ascend_950pr_qwen4_tp2.yaml", "ascend_950pr_dsv41_tp8.yaml"):
        path = repo_root / "profiles" / "templates" / name
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = DeployProfileSpec.model_validate(raw)
        assert spec.hardware == "huawei-ascend-950pr"
        assert spec.docker_gpus is False
        assert "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro" in spec.extra_mounts
