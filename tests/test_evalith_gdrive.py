"""Unit tests for Evalith idempotent Google Drive archiver (`evalith sync-gdrive`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from evalith.gdrive_sync import GDriveArchiveSync, GDriveSyncReport


class FakeGDriveBackend:
    """In-memory fake for the `gdrive` CLI (`readonly` / `mutate`)."""

    def __init__(self, *, fail_once_rate_limit: bool = False) -> None:
        self._counter = 1000
        self.folders: dict[str, dict[str, Any]] = {}
        self.children: dict[str, list[dict[str, Any]]] = {"ROOT": []}
        self.uploaded_contents: dict[str, str] = {}
        self.calls: list[list[str]] = []
        self._fail_once = fail_once_rate_limit

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:016d}"

    def run(self, cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if self._fail_once and len(self.calls) == 2:
            self._fail_once = False
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="googleapi: Error 403: Quota exceeded ... rateLimitExceeded",
            )

        assert cmd[0] == "gdrive"
        ns = cmd[1]
        sub = cmd[2]

        if ns == "readonly" and sub == "ls":
            # gdrive readonly ls [folder_id] --max 500 --json
            parent = "ROOT"
            if len(cmd) > 3 and not cmd[3].startswith("-"):
                parent = cmd[3]
            items = self.children.get(parent, [])
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(items), stderr="")

        if ns == "mutate" and sub == "mkdir":
            name = cmd[3]
            parent = "ROOT"
            if "--parent" in cmd:
                parent = cmd[cmd.index("--parent") + 1]
            fid = self._next_id("fld")
            entry = {
                "id": fid,
                "name": name,
                "mimeType": "application/vnd.google-apps.folder",
            }
            self.children.setdefault(parent, []).append(entry)
            self.children.setdefault(fid, [])
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(entry), stderr="")

        if ns == "mutate" and sub == "upload":
            local_path = Path(cmd[3])
            parent = cmd[cmd.index("--parent") + 1]
            fid = self._next_id("fil")
            entry = {
                "id": fid,
                "name": local_path.name,
                "mimeType": "application/octet-stream",
            }
            self.children.setdefault(parent, []).append(entry)
            self.uploaded_contents[fid] = local_path.read_text(encoding="utf-8", errors="replace")
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(entry), stderr="")

        if ns == "mutate" and sub == "update":
            fid = cmd[3]
            local_path = Path(cmd[4])
            self.uploaded_contents[fid] = local_path.read_text(encoding="utf-8", errors="replace")
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"id": fid}), stderr="")

        raise AssertionError(f"Unexpected gdrive command: {cmd}")


def test_gdrive_sync_tree_idempotent_and_retries_rate_limit(tmp_path: Path) -> None:
    receipts = tmp_path / "receipts"
    nested = receipts / "subrun"
    nested.mkdir(parents=True)
    (receipts / ".gitkeep").write_text("", encoding="utf-8")
    (receipts / ".DS_Store").write_text("junk", encoding="utf-8")
    (receipts / "r1.json").write_text('{"ok": true}\n', encoding="utf-8")
    (receipts / "ledger.jsonl").write_text('{"run": 1}\n', encoding="utf-8")
    (nested / "notes.md").write_text("# Run notes\n", encoding="utf-8")

    fake = FakeGDriveBackend(fail_once_rate_limit=True)
    sleeps: list[float] = []
    syncer = GDriveArchiveSync(
        root_folder_name="evalith-archive",
        runner=fake.run,
        sleep_fn=sleeps.append,
    )
    manifest = tmp_path / "gdrive-sync-manifest.json"
    rep1 = syncer.sync_tree(
        receipts,
        remote_subdir="ppu-zw810e/qwen4-35b-a3b/tp2",
        manifest_path=manifest,
    )
    assert rep1.errors == []
    assert rep1.uploaded_files == ["ledger.jsonl", "r1.json", "subrun/notes.md"]
    assert rep1.updated_files == []
    assert ".gitkeep" in rep1.skipped_files
    assert ".DS_Store" in rep1.skipped_files
    assert len(sleeps) == 1  # retried once after rateLimitExceeded
    assert manifest.is_file()
    loaded_manifest = GDriveSyncReport.model_validate_json(manifest.read_text(encoding="utf-8"))
    assert loaded_manifest.target_folder_id == rep1.target_folder_id

    # Second run must update all 3 files in place without creating duplicates.
    rep2 = syncer.sync_tree(receipts, remote_subdir="ppu-zw810e/qwen4-35b-a3b/tp2")
    assert rep2.errors == []
    assert rep2.uploaded_files == []
    assert rep2.updated_files == ["ledger.jsonl", "r1.json", "subrun/notes.md"]
    assert rep2.target_folder_id == rep1.target_folder_id


def test_gdrive_sync_scrub_preserves_original_file(tmp_path: Path) -> None:
    src = tmp_path / "raw_log.txt"
    original_text = "host=10.8.99.42 model=/data/models/Qwen4-35B-A3B\n"
    src.write_text(original_text, encoding="utf-8")

    fake = FakeGDriveBackend()
    syncer = GDriveArchiveSync(root_folder_name="evalith-archive", runner=fake.run)
    rep = syncer.sync_tree(src, scrub=True)
    assert rep.errors == []
    assert rep.scrubbed is True
    assert rep.uploaded_files == ["raw_log.txt"]
    # Original local file untouched
    assert src.read_text(encoding="utf-8") == original_text
    # Uploaded payload sanitized
    uploaded_payload = next(iter(fake.uploaded_contents.values()))
    assert "10.8.99.42" not in uploaded_payload
    assert "<REDACTED:private_ipv4>" in uploaded_payload
    assert "<REDACTED:host_user_path>" in uploaded_payload


def test_cli_scrub_check_accepts_directory() -> None:
    from typer.testing import CliRunner

    from evalith.cli import app

    repo_root = Path(__file__).resolve().parents[1]
    runner = CliRunner()
    res = runner.invoke(app, ["scrub-check", str(repo_root / "baselines")])
    assert res.exit_code == 0, res.output
    assert "Privacy scan clean" in res.output
