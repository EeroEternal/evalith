"""Built-in and file-based SuiteSpec / DeployProfileSpec loaders."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from evalith.schema import DeployProfileSpec, SuiteSpec

_BUILTIN_DIR = Path(__file__).resolve().parent / "builtin_suites"


def list_builtin_suites() -> list[str]:
    if not _BUILTIN_DIR.is_dir():
        return []
    return sorted(p.stem for p in _BUILTIN_DIR.glob("*.json"))


def load_suite(name_or_path: str) -> SuiteSpec:
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return _parse_model(p, SuiteSpec)
    builtin = _BUILTIN_DIR / f"{name_or_path}.json"
    if builtin.is_file():
        return _parse_model(builtin, SuiteSpec)
    avail = ", ".join(list_builtin_suites()) or "(none)"
    raise FileNotFoundError(
        f"Suite {name_or_path!r} not found as file or built-in suite (available: {avail})"
    )


def load_deploy_profile(path: str | Path) -> DeployProfileSpec:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Deploy profile not found: {p}")
    return _parse_model(p, DeployProfileSpec)


def _parse_model(path: Path, cls):
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(raw)
        return cls.model_validate(data)
    return cls.model_validate(json.loads(raw))
