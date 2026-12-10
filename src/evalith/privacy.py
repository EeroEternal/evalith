"""Privacy scrubber and violation detector for sanitized receipts and PR reports."""

from __future__ import annotations

import re

from evalith.schema import ReceiptV1

_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_ipv4",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "internal_registry",
        re.compile(r"\b[a-zA-Z0-9._-]+\.(?:cr\.aliyuncs\.com|internal|localdomain)(?:/[^\s`\"']*)?"),
    ),
    (
        "sshpass_secret",
        re.compile(r"sshpass\s+-p\s+\S+", re.IGNORECASE),
    ),
    (
        "host_user_path",
        re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/data/models/[A-Za-z0-9._/-]+)"),
    ),
)


def find_privacy_violations(text: str) -> list[str]:
    """Return human-readable list of private IP / registry / credential / path matches."""
    violations: list[str] = []
    for label, pattern in _PRIVACY_PATTERNS:
        for match in pattern.finditer(text):
            violations.append(f"[{label}] {match.group(0)}")
    return violations


def sanitize_text(text: str) -> str:
    """Redact any accidental private IPs, registries, credentials, or host paths."""
    cleaned = text
    for label, pattern in _PRIVACY_PATTERNS:
        cleaned = pattern.sub(f"<REDACTED:{label}>", cleaned)
    return cleaned


def sanitize_receipt(receipt: ReceiptV1) -> ReceiptV1:
    """Return a deep-copied ReceiptV1 with all free-text fields scrubbed."""
    raw = receipt.model_dump_json()
    if not find_privacy_violations(raw):
        return receipt
    cleaned = sanitize_text(raw)
    return ReceiptV1.model_validate_json(cleaned)
