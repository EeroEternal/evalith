"""Idempotent long-term Google Drive archiver for Evalith benchmark & receipt trees.

Uses the bare `gdrive` CLI (`readonly` / `mutate` subcommands) so credentials and
OAuth scopes stay managed by the host gdrive plugin rather than inside Evalith.
Never alters sharing permissions and never invokes destructive delete/trash ops.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evalith.privacy import sanitize_text

_FOLDER_MIME = "application/vnd.google-apps.folder"
_TEXT_SCRUB_SUFFIXES = frozenset({".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".csv", ".tsv", ".log", ".patch"})
_IGNORED_FILENAMES = frozenset({".DS_Store", ".gitkeep", "Thumbs.db", "gdrive-sync-manifest.json"})
_IGNORED_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".ruff_cache"})
_IGNORED_SUFFIXES = frozenset({".pyc", ".pyo", ".tmp", ".swp"})

_TRANSIENT_MARKERS = (
    "ratelimitexceeded",
    "quota exceeded",
    "rate limit",
    "user rate limit",
    "too many requests",
    "429",
    "500",
    "502",
    "503",
    "504",
    "backenderror",
    "internalerror",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "connection reset",
    "broken pipe",
    "eof",
)

_ID_LINE_RE = re.compile(r"\b(?:id|ID)[:=\s]+([A-Za-z0-9_-]{15,})\b")

CommandRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]


class GDriveSyncReport(BaseModel):
    """Structured receipt for an Evalith Google Drive archive sync."""

    schema_version: str = "evalith.gdrive_sync.v1"
    synced_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    root_folder_id: str
    root_folder_name: str | None = None
    target_folder_id: str
    root_folder_url: str
    target_folder_url: str
    uploaded_files: list[str] = Field(default_factory=list)
    updated_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    total_bytes: int = 0
    scrubbed: bool = False
    manifest_path: str | None = None


def _default_runner(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def _folder_url(folder_id: str) -> str:
    return f"https://drive.google.com/drive/folders/{folder_id}"


def _extract_id_from_output(output: str) -> str | None:
    stripped = output.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict) and data.get("id"):
                return str(data["id"])
        except json.JSONDecodeError:
            pass
    m = _ID_LINE_RE.search(stripped)
    if m:
        return m.group(1)
    return None


def is_archivable_file(path: Path) -> bool:
    """Return True if a local file should be included in a full Drive archive."""
    if not path.is_file():
        return False
    if path.name in _IGNORED_FILENAMES or path.name.startswith("."):
        return False
    if path.suffix.lower() in _IGNORED_SUFFIXES:
        return False
    return not any(part in _IGNORED_DIR_NAMES or part.startswith(".") for part in path.parent.parts)


class GDriveArchiveSync:
    """Idempotent recursive archiver to Google Drive via the `gdrive` CLI."""

    def __init__(
        self,
        *,
        root_folder_id: str | None = None,
        root_folder_name: str = "evalith-archive",
        gdrive_bin: str = "gdrive",
        max_retries: int = 6,
        base_backoff_sec: float = 2.0,
        max_backoff_sec: float = 25.0,
        timeout_sec: int = 120,
        max_workers: int = 1,
        runner: CommandRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._root_folder_id: str | None = root_folder_id.strip() if root_folder_id else None
        self.root_folder_name = root_folder_name.strip() or "evalith-archive"
        self.gdrive_bin = gdrive_bin
        self.max_retries = max(1, max_retries)
        self.base_backoff_sec = max(0.0, base_backoff_sec)
        self.max_backoff_sec = max(self.base_backoff_sec, max_backoff_sec)
        self.timeout_sec = max(5, timeout_sec)
        self.max_workers = max(1, max_workers)
        self._runner = runner or _default_runner
        self._sleep = sleep_fn

    def _run_gdrive(self, subargs: list[str]) -> str:
        cmd = [self.gdrive_bin, *subargs]
        last_err = ""
        for attempt in range(self.max_retries):
            try:
                proc = self._runner(cmd, self.timeout_sec)
                if proc.returncode == 0:
                    return (proc.stdout or "").strip()
                last_err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
            except subprocess.TimeoutExpired as exc:
                last_err = f"timeout after {self.timeout_sec}s: {exc}"
            lowered = last_err.lower()
            is_transient = any(marker in lowered for marker in _TRANSIENT_MARKERS)
            if not is_transient or attempt + 1 >= self.max_retries:
                break
            delay = min(self.max_backoff_sec, self.base_backoff_sec * (2**attempt))
            self._sleep(delay)
        raise RuntimeError(f"gdrive {' '.join(subargs[:3])} failed: {last_err}")

    def list_children(self, folder_id: str | None = None) -> list[dict[str, Any]]:
        args = ["readonly", "ls"]
        if folder_id:
            args.append(folder_id)
        args.extend(["--max", "500", "--json"])
        out = self._run_gdrive(args)
        if not out:
            return []
        parsed = json.loads(out)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict) and isinstance(parsed.get("files"), list):
            return [item for item in parsed["files"] if isinstance(item, dict)]
        return []

    def ensure_root_folder(self) -> str:
        if self._root_folder_id:
            return self._root_folder_id
        for item in self.list_children(None):
            if item.get("name") == self.root_folder_name and item.get("mimeType") == _FOLDER_MIME:
                self._root_folder_id = str(item["id"])
                return self._root_folder_id
        out = self._run_gdrive(["mutate", "mkdir", self.root_folder_name, "--json"])
        created_id = _extract_id_from_output(out)
        if created_id:
            self._root_folder_id = created_id
            return created_id
        for item in self.list_children(None):
            if item.get("name") == self.root_folder_name and item.get("mimeType") == _FOLDER_MIME:
                self._root_folder_id = str(item["id"])
                return self._root_folder_id
        raise RuntimeError(f"Created Drive root folder `{self.root_folder_name}` could not be resolved")

    def ensure_subfolder(self, name: str, parent_id: str) -> str:
        for item in self.list_children(parent_id):
            if item.get("name") == name and item.get("mimeType") == _FOLDER_MIME:
                return str(item["id"])
        out = self._run_gdrive(["mutate", "mkdir", name, "--parent", parent_id, "--json"])
        created_id = _extract_id_from_output(out)
        if created_id:
            return created_id
        for item in self.list_children(parent_id):
            if item.get("name") == name and item.get("mimeType") == _FOLDER_MIME:
                return str(item["id"])
        raise RuntimeError(
            f"Created Drive subfolder `{name}` under `{parent_id}` could not be resolved"
        )

    def ensure_path(self, rel_subdir: str | None, base_folder_id: str) -> str:
        current = base_folder_id
        if not rel_subdir:
            return current
        parts = [p.strip() for p in rel_subdir.replace("\\", "/").split("/") if p.strip() and p.strip() != "."]
        for part in parts:
            current = self.ensure_subfolder(part, current)
        return current

    def _prepare_upload_source(
        self, path: Path, *, scrub: bool, tmp_dir: Path | None
    ) -> Path:
        if not scrub or tmp_dir is None or path.suffix.lower() not in _TEXT_SCRUB_SUFFIXES:
            return path
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = sanitize_text(raw)
        if cleaned == raw:
            return path
        out_path = tmp_dir / path.name
        out_path.write_text(cleaned, encoding="utf-8")
        return out_path

    def sync_tree(
        self,
        local_source: Path,
        *,
        remote_subdir: str | None = None,
        scrub: bool = False,
        manifest_path: Path | None = None,
        progress_cb: Callable[[str, str, int], None] | None = None,
    ) -> GDriveSyncReport:
        """Recursively sync a local file or directory tree to Google Drive (idempotent)."""
        src = local_source.expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Local archive source does not exist: {src}")

        root_id = self.ensure_root_folder()
        target_id = self.ensure_path(remote_subdir, root_id)

        # Group files by relative parent directory so each Drive folder is listed once.
        groups: dict[str, list[Path]] = {}
        skipped: list[str] = []
        if src.is_file():
            groups[""] = [src]
        else:
            for item in sorted(src.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(src)
                if (
                    item.name in _IGNORED_FILENAMES
                    or item.name.startswith(".")
                    or item.suffix.lower() in _IGNORED_SUFFIXES
                    or any(p in _IGNORED_DIR_NAMES or p.startswith(".") for p in rel.parts[:-1])
                ):
                    skipped.append(rel.as_posix())
                    continue
                parent_key = "" if rel.parent == Path(".") else rel.parent.as_posix()
                groups.setdefault(parent_key, []).append(item)

        uploaded: list[str] = []
        updated: list[str] = []
        errors: list[str] = []
        total_bytes = 0

        with tempfile.TemporaryDirectory(prefix="evalith_gdrive_") as tmp_str:
            tmp_dir = Path(tmp_str)
            for rel_dir in sorted(groups.keys()):
                folder_id = self.ensure_path(rel_dir, target_id) if rel_dir else target_id
                existing = {
                    str(item["name"]): str(item["id"])
                    for item in self.list_children(folder_id)
                    if item.get("mimeType") != _FOLDER_MIME
                    and item.get("name")
                    and item.get("id")
                }
                files = groups[rel_dir]

                def _sync_one(
                    fpath: Path,
                    *,
                    _folder_id: str = folder_id,
                    _existing: dict[str, str] = existing,
                    _rel_dir: str = rel_dir,
                ) -> tuple[str, str, int]:
                    rel_display = f"{_rel_dir}/{fpath.name}" if _rel_dir else fpath.name
                    size = fpath.stat().st_size
                    sub_tmp = tmp_dir / (_rel_dir.replace("/", "_") or "root")
                    if scrub:
                        sub_tmp.mkdir(parents=True, exist_ok=True)
                    upload_src = self._prepare_upload_source(
                        fpath, scrub=scrub, tmp_dir=sub_tmp if scrub else None
                    )
                    if fpath.name in _existing:
                        self._run_gdrive(["mutate", "update", _existing[fpath.name], str(upload_src)])
                        action = "updated"
                    else:
                        self._run_gdrive(["mutate", "upload", str(upload_src), "--parent", _folder_id])
                        action = "uploaded"
                    if progress_cb is not None:
                        progress_cb(action, rel_display, size)
                    return rel_display, action, size

                if self.max_workers <= 1 or len(files) <= 1:
                    for fp in files:
                        try:
                            rel_name, action, sz = _sync_one(fp)
                            total_bytes += sz
                            (updated if action == "updated" else uploaded).append(rel_name)
                        except Exception as exc:
                            rel_name = f"{rel_dir}/{fp.name}" if rel_dir else fp.name
                            errors.append(f"{rel_name}: {exc}")
                else:
                    with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                        fut_map = {pool.submit(_sync_one, fp): fp for fp in files}
                        for fut in as_completed(fut_map):
                            fp = fut_map[fut]
                            try:
                                rel_name, action, sz = fut.result()
                                total_bytes += sz
                                (updated if action == "updated" else uploaded).append(rel_name)
                            except Exception as exc:
                                rel_name = f"{rel_dir}/{fp.name}" if rel_dir else fp.name
                                errors.append(f"{rel_name}: {exc}")

        uploaded.sort()
        updated.sort()
        skipped.sort()
        errors.sort()

        report = GDriveSyncReport(
            root_folder_id=root_id,
            root_folder_name=self.root_folder_name if self._root_folder_id else None,
            target_folder_id=target_id,
            root_folder_url=_folder_url(root_id),
            target_folder_url=_folder_url(target_id),
            uploaded_files=uploaded,
            updated_files=updated,
            skipped_files=skipped,
            errors=errors,
            total_bytes=total_bytes,
            scrubbed=scrub,
            manifest_path=str(manifest_path) if manifest_path is not None else None,
        )
        if manifest_path is not None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return report
