"""Safe remote Docker overlay sandbox manager with free-GPU detection and guaranteed cleanup."""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from evalith.schema import DeployProfileSpec


@dataclass(frozen=True)
class RemoteHostConfig:
    """Connection parameters for a remote accelerator host (sourced from CLI/env, never committed)."""

    host: str
    user: str = "root"
    port: int = 22
    password_env: str | None = None
    control_path: str | None = None


def parse_occupied_gpu_ids(env_lines: str, *, total_gpus: int | None = None) -> set[int]:
    """Parse GPU indices occupied by running containers from `docker inspect` env output."""
    occupied: set[int] = set()
    for raw_line in env_lines.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for prefix in (
            "CUDA_VISIBLE_DEVICES=",
            "NVIDIA_VISIBLE_DEVICES=",
            "HIP_VISIBLE_DEVICES=",
            "ROCR_VISIBLE_DEVICES=",
            "HGGC_VISIBLE_DEVICES=",
            "ASCEND_RT_VISIBLE_DEVICES=",
        ):
            if line.startswith(prefix):
                val = line[len(prefix) :].strip()
                if not val or val.lower() in ("none", "void"):
                    continue
                for part in val.split(","):
                    tok = part.strip()
                    if not tok.isdecimal():
                        if total_gpus is None:
                            raise RuntimeError("Cannot resolve GPU allocation without inventory")
                        return set(range(total_gpus))
                    occupied.add(int(tok))
    return occupied


def occupied_from_inventory(lines: str, total_gpus: int) -> set[int]:
    occupied = parse_occupied_gpu_ids(lines, total_gpus=total_gpus)
    for line in lines.splitlines():
        if not line.startswith("requests="):
            continue
        for request in json.loads(line.removeprefix("requests=")) or []:
            ids = request.get("DeviceIDs")
            if not ids or any(not i.isdecimal() for i in ids):
                return set(range(total_gpus))
            occupied.update(map(int, ids))
    return occupied


def select_free_gpus(
    *,
    total_gpus: int,
    occupied_gpus: set[int],
    needed: int,
    allowed_gpu_ids: list[int] | None = None,
) -> list[int]:
    """Deterministically select `needed` strictly free GPUs without touching occupied cards."""
    candidates = allowed_gpu_ids if allowed_gpu_ids is not None else list(range(total_gpus))
    free = [
        gpu for gpu in dict.fromkeys(candidates)
        if 0 <= gpu < total_gpus and gpu not in occupied_gpus
    ]
    if len(free) < needed:
        raise RuntimeError(
            f"Insufficient free GPUs: need {needed}, free={free}, occupied={sorted(occupied_gpus)}"
        )
    return free[:needed]


def discover_overlay_files(
    repo_root: Path,
    *,
    explicit_files: list[str] | None = None,
    base_ref: str = "HEAD",
) -> list[str]:
    """Return repo-relative files to mount as read-only overlays inside the container."""
    if explicit_files:
        rel_paths = [str(Path(p)) for p in explicit_files]
    else:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-only", base_ref],
            capture_output=True,
            text=True,
            check=True,
        )
        rel_paths = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    existing: list[str] = []
    for rel in rel_paths:
        full = repo_root / rel
        if full.is_file():
            existing.append(rel)
    return existing


def build_ssh_cmd(host_cfg: RemoteHostConfig) -> list[str]:
    cmd: list[str] = []
    if host_cfg.password_env and os.environ.get(host_cfg.password_env):
        cmd.extend(["sshpass", "-e"])
    cmd.extend(
        [
            "ssh",
            "-p",
            str(host_cfg.port),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
    )
    if host_cfg.control_path:
        cmd.extend(
            [
                "-o",
                "ControlMaster=auto",
                "-o",
                f"ControlPath={host_cfg.control_path}",
                "-o",
                "ControlPersist=300",
            ]
        )
    cmd.append(f"{host_cfg.user}@{host_cfg.host}")
    return cmd


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_ssh_tunnel_cmd(
    host_cfg: RemoteHostConfig,
    *,
    local_port: int,
    remote_port: int,
) -> list[str]:
    """Construct a non-interactive SSH local port-forwarding command for NAT-behind GPU hosts."""
    cmd: list[str] = []
    if host_cfg.password_env and os.environ.get(host_cfg.password_env):
        cmd.extend(["sshpass", "-e"])
    cmd.extend(
        [
            "ssh",
            "-N",
            "-p",
            str(host_cfg.port),
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            f"{host_cfg.user}@{host_cfg.host}",
        ]
    )
    return cmd


def build_docker_run_cmd(
    profile: DeployProfileSpec,
    *,
    container_name: str,
    gpu_ids: list[int],
    remote_overlay_dir: str,
    remote_cache_dir: str,
    overlay_rel_paths: list[str],
) -> list[str]:
    """Construct a safe, cache-isolated `docker run -d` command with `:ro` file overlays."""
    gpu_csv = ",".join(str(g) for g in gpu_ids)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--network",
        "host",
        "--ipc",
        "host",
        "--shm-size",
        profile.shm_size,
        "--privileged",
    ]
    if profile.docker_gpus:
        cmd.extend(["--gpus", f"device={gpu_csv}"])
    # Never set both ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES to the same physical
    # indices: on DTK/ROCm, ROCR filters and renumbers to 0..N-1 first, causing HIP to
    # double-filter non-zero indices (e.g. 4,5,6,7 -> 0 visible devices).
    cmd.extend(
        [
            "-e",
            f"CUDA_VISIBLE_DEVICES={gpu_csv}",
            "-e",
            f"NVIDIA_VISIBLE_DEVICES={gpu_csv}",
            "-e",
            f"HIP_VISIBLE_DEVICES={gpu_csv}",
            "-e",
            f"HGGC_VISIBLE_DEVICES={gpu_csv}",
            "-e",
            f"ASCEND_RT_VISIBLE_DEVICES={gpu_csv}",
        ]
    )
    for cache_key in profile.cache_env_keys:
        sub = cache_key.lower()
        cmd.extend(["-e", f"{cache_key}=/tmp/evalith_cache/{sub}"])
    for k, v in profile.env.items():
        cmd.extend(["-e", f"{k}={v}"])
    cmd.extend(
        [
            "-v",
            f"{profile.model_host_dir}:{profile.model_container_dir}:ro",
            "-v",
            f"{remote_cache_dir}:/tmp/evalith_cache",
        ]
    )
    for mount in profile.extra_mounts:
        cmd.extend(["-v", mount])
    for rel in overlay_rel_paths:
        src = f"{remote_overlay_dir}/{rel}"
        dst = f"{profile.container_repo_root.rstrip('/')}/{rel}"
        cmd.extend(["-v", f"{src}:{dst}:ro"])
    cmd.append(profile.docker_image)
    cmd.extend(profile.serve_args)
    return cmd


class RemoteDockerSandbox:
    """Context manager that deploys a temporary overlay container and guarantees cleanup."""

    def __init__(
        self,
        host_cfg: RemoteHostConfig,
        profile: DeployProfileSpec,
        *,
        run_id: str,
        overlay_repo: Path | None = None,
        overlay_files: list[str] | None = None,
        keep_container: bool = False,
        persist_cache_dir: str | None = None,
        ssh_tunnel: bool = False,
    ) -> None:
        self.host_cfg = host_cfg
        self.profile = profile
        self.run_id = run_id
        self.overlay_repo = overlay_repo
        self.overlay_files = overlay_files
        self.keep_container = keep_container
        self.ssh_tunnel = ssh_tunnel
        self.container_name = f"evalith-{run_id}"
        self.remote_overlay_dir = f"/tmp/evalith_{run_id}_overlay"
        self.remote_cache_dir = persist_cache_dir or f"/tmp/evalith_{run_id}_cache"
        self._own_cache_dir = persist_cache_dir is None
        self.allocated_gpus: list[int] = []
        self._tunnel_proc: subprocess.Popen[bytes] | None = None
        self.local_tunnel_port: int | None = None

    @property
    def endpoint_url(self) -> str:
        if self.ssh_tunnel and self.local_tunnel_port is not None:
            return f"http://127.0.0.1:{self.local_tunnel_port}"
        return f"http://{self.host_cfg.host}:{self.profile.serve_port}"

    def _run_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.host_cfg.password_env and self.host_cfg.password_env in env:
            env["SSHPASS"] = env[self.host_cfg.password_env]
        return env

    def _ssh(self, remote_cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = [*build_ssh_cmd(self.host_cfg), remote_cmd]
        return subprocess.run(cmd, capture_output=True, text=True, env=self._run_env(), check=check)

    def _detect_occupied_gpus(self) -> set[int]:
        script = (
            "set -eo pipefail; ids=$(docker ps -q); for c in $ids; do "
            "docker inspect -f 'requests={{json .HostConfig.DeviceRequests}}"
            "{{println}}{{range .Config.Env}}{{println .}}{{end}}' "
            '"$c" | sed -n -E '
            "'/^(requests|(CUDA|NVIDIA|HIP|ROCR|HGGC|ASCEND_RT)_VISIBLE_DEVICES)=/p'; done"
        )
        proc = self._ssh("bash -c " + shlex.quote(script), check=True)
        return occupied_from_inventory(proc.stdout, self.profile.total_host_gpus)

    def _upload_overlays(self, rel_paths: list[str]) -> None:
        assert self.overlay_repo is not None
        if not rel_paths:
            return
        tar_cmd = ["tar", "-C", str(self.overlay_repo), "-czf", "-", *rel_paths]
        ssh_cmd = [
            *build_ssh_cmd(self.host_cfg),
            f"mkdir -p {shlex.quote(self.remote_overlay_dir)} && "
            f"tar -xzf - -C {shlex.quote(self.remote_overlay_dir)}",
        ]
        tar_env = os.environ.copy()
        tar_env["COPYFILE_DISABLE"] = "1"
        tar_proc = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, env=tar_env)
        try:
            ssh_proc = subprocess.run(
                ssh_cmd,
                stdin=tar_proc.stdout,
                capture_output=True,
                text=True,
                env=self._run_env(),
                check=True,
            )
            _ = ssh_proc
        finally:
            if tar_proc.stdout is not None:
                tar_proc.stdout.close()
            rc = tar_proc.wait()
            if rc != 0:
                raise RuntimeError(f"tar overlay packaging failed with exit code {rc}")

    def __enter__(self) -> RemoteDockerSandbox:
        occupied = self._detect_occupied_gpus()
        self.allocated_gpus = select_free_gpus(
            total_gpus=self.profile.total_host_gpus,
            occupied_gpus=occupied,
            needed=self.profile.tp_size,
            allowed_gpu_ids=self.profile.allowed_gpu_ids,
        )
        rel_paths: list[str] = []
        if self.overlay_repo is not None:
            rel_paths = discover_overlay_files(
                self.overlay_repo, explicit_files=self.overlay_files
            )
            self._upload_overlays(rel_paths)

        self._ssh(
            f"docker rm -f {shlex.quote(self.container_name)} 2>/dev/null || true; "
            f"mkdir -p {shlex.quote(self.remote_cache_dir)}",
            check=True,
        )
        docker_cmd = build_docker_run_cmd(
            self.profile,
            container_name=self.container_name,
            gpu_ids=self.allocated_gpus,
            remote_overlay_dir=self.remote_overlay_dir,
            remote_cache_dir=self.remote_cache_dir,
            overlay_rel_paths=rel_paths,
        )
        self._ssh(" ".join(shlex.quote(tok) for tok in docker_cmd), check=True)
        self._wait_ready()
        if self.ssh_tunnel:
            self._start_ssh_tunnel()
        return self

    def _start_ssh_tunnel(self) -> None:
        local_port = _pick_free_local_port()
        cmd = build_ssh_tunnel_cmd(
            self.host_cfg,
            local_port=local_port,
            remote_port=self.profile.serve_port,
        )
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=self._run_env(),
        )
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"SSH tunnel exited prematurely ({proc.returncode}): {err.strip()}")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                if probe.connect_ex(("127.0.0.1", local_port)) == 0:
                    self._tunnel_proc = proc
                    self.local_tunnel_port = local_port
                    return
            time.sleep(0.25)
        proc.terminate()
        raise TimeoutError(f"SSH tunnel on 127.0.0.1:{local_port} did not open within 15s")

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.profile.ready_timeout_s
        port = self.profile.serve_port
        cname = shlex.quote(self.container_name)
        while time.monotonic() < deadline:
            chk = self._ssh(
                f"if curl -sf http://127.0.0.1:{port}/health >/dev/null 2>&1; then echo READY; "
                f'elif ! docker ps --format "{{{{.Names}}}}" | grep -qx {cname}; then echo EXITED; '
                f"else echo WAIT; fi",
                check=False,
            )
            state = chk.stdout.strip()
            if state == "READY":
                return
            if state == "EXITED":
                logs = self._ssh(f"docker logs {cname} 2>&1 | tail -n 40", check=False).stdout
                raise RuntimeError(f"Sandbox container {self.container_name} exited:\n{logs}")
            time.sleep(5)
        raise TimeoutError(
            f"Sandbox container {self.container_name} did not become ready within "
            f"{self.profile.ready_timeout_s}s"
        )

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tunnel_proc is not None:
            self._tunnel_proc.terminate()
            try:
                self._tunnel_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._tunnel_proc.kill()
            self._tunnel_proc = None
            self.local_tunnel_port = None
        if self.keep_container:
            return
        cname = shlex.quote(self.container_name)
        rm_dirs = [shlex.quote(self.remote_overlay_dir)]
        if self._own_cache_dir:
            rm_dirs.append(shlex.quote(self.remote_cache_dir))
        self._ssh(
            f"docker stop -t 15 {cname} 2>/dev/null || true; "
            f"docker rm -f {cname} 2>/dev/null || true; rm -rf {' '.join(rm_dirs)}",
            check=False,
        )
