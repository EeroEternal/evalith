from __future__ import annotations

from pathlib import Path

import yaml

from evalith.deploy import build_docker_run_cmd, parse_occupied_gpu_ids
from evalith.schema import DeployProfileSpec


def test_parse_occupied_gpu_ids_includes_hip_and_rocr_visible_devices() -> None:
    env_dump = "\n".join(
        [
            "PATH=/usr/local/bin:/usr/bin",
            "HIP_VISIBLE_DEVICES=0,1",
            "ROCR_VISIBLE_DEVICES=2,3",
            "CUDA_VISIBLE_DEVICES=none",
        ]
    )
    assert parse_occupied_gpu_ids(env_dump) == {0, 1, 2, 3}


def test_build_docker_run_cmd_emits_dcu_env_and_extra_mounts() -> None:
    profile = DeployProfileSpec(
        profile_id="dcu_bw1000_test",
        engine="zstep",
        hardware="hygon-dcu-bw1000",
        model="Qwen/Qwen4-35B-A3B",
        tp_size=4,
        total_host_gpus=8,
        docker_image="zstep-dcu-bw1000:dtk2610-py3.12",
        docker_gpus=False,
        model_host_dir="/path/to/model",
        extra_mounts=["/opt/hyhal:/opt/hyhal:ro"],
        env={
            "ZSTEP_BACKEND": "dcu",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        },
    )
    cmd = build_docker_run_cmd(
        profile,
        container_name="evalith-dcu-test",
        gpu_ids=[4, 5, 6, 7],
        remote_overlay_dir="/tmp/ov",
        remote_cache_dir="/tmp/cache",
        overlay_rel_paths=[],
    )
    assert "HIP_VISIBLE_DEVICES=4,5,6,7" in cmd
    assert not any(tok.startswith("ROCR_VISIBLE_DEVICES=") for tok in cmd)
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False" in cmd
    assert "--gpus" not in cmd
    assert "/opt/hyhal:/opt/hyhal:ro" in cmd


def test_dcu_bw1000_templates_validate() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for name, expected_tp in (
        ("dcu_bw1000_qwen4_tp8.yaml", 8),
        ("dcu_bw1000_qwen4_tp4.yaml", 4),
    ):
        path = repo_root / "profiles" / "templates" / name
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = DeployProfileSpec.model_validate(raw)
        assert spec.hardware == "hygon-dcu-bw1000"
        assert spec.tp_size == expected_tp
        assert spec.docker_gpus is False
        assert "/opt/hyhal:/opt/hyhal:ro" in spec.extra_mounts
        assert spec.env["ZSTEP_BACKEND"] == "dcu"
        assert spec.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"
        assert "--no-enable-prefix-caching" in spec.serve_args
        assert "--enable-prefix-caching" not in spec.serve_args
        # Dockerfile.dcu uses `ENTRYPOINT ["zs-server"]`, so serve_args must start
        # directly with the `serve` subcommand (never a redundant `zstep` prefix).
        assert spec.serve_args[0] == "serve"
        cmd = build_docker_run_cmd(
            spec,
            container_name=f"evalith-dcu-tp{expected_tp}",
            gpu_ids=list(range(expected_tp)),
            remote_overlay_dir="/tmp/ov",
            remote_cache_dir="/tmp/cache",
            overlay_rel_paths=[],
        )
        img_idx = cmd.index(spec.docker_image)
        effective_container_argv = ["zs-server", *cmd[img_idx + 1 :]]
        assert effective_container_argv[:2] == ["zs-server", "serve"]
        assert "zstep" not in effective_container_argv[:3]
