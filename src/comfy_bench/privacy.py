"""Redaction and a final scan for values a shared report must not contain.

The scan looks for shapes (addresses, URL schemes, absolute paths). It does
not look for any particular person, machine, or directory name.
"""

from __future__ import annotations

import re

_IPV4 = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
_IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b")
_URL = re.compile(r"\b(?:https?|wss?|file)://[^\s\"'<>]+", re.IGNORECASE)
_UNC = re.compile(r"\\\\[^\s\"']+")
_WIN_PATH = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")
_TILDE = re.compile(r"~[\\/][^\s\"']*")
_POSIX_ABS = re.compile(r"(?<![A-Za-z0-9])/(?:[A-Za-z0-9._+-]+/){1,}[A-Za-z0-9._+-]+")
_HOME_MARKERS = ("/home/", "/Users/", "/private/")

_REDACTED = "[redacted]"


def redact_text(text: str) -> str:
    """Replace paths, URLs, and addresses in a free-text error string."""
    if not text:
        return ""
    cleaned = _URL.sub(_REDACTED, text)
    cleaned = _UNC.sub(_REDACTED, cleaned)
    cleaned = _WIN_PATH.sub(_REDACTED, cleaned)
    cleaned = _TILDE.sub(_REDACTED, cleaned)
    cleaned = _POSIX_ABS.sub(_REDACTED, cleaned)
    cleaned = _IPV4.sub(_REDACTED, cleaned)
    cleaned = _IPV6.sub(_REDACTED, cleaned)
    return cleaned


def safe_error_message(text: str, limit: int = 300) -> str:
    """A short error string that is safe to store in a report."""
    cleaned = redact_text(text).strip()
    if not cleaned:
        return "the run failed"
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    if find_privacy_issues(cleaned):
        return "the run failed"
    return cleaned


def find_privacy_issues(text: str) -> list[str]:
    """Return issue codes for shapes that must not appear in a shared report.

    The codes are generic. The matched text is not returned.
    """
    issues: list[str] = []
    if "://" in text:
        issues.append("url")
    if _IPV4.search(text):
        issues.append("ipv4")
    if _IPV6.search(text):
        issues.append("ipv6")
    if re.search(r"[A-Za-z]:[/\\]", text):
        issues.append("windows-path")
    if "\\\\" in text:
        issues.append("unc")
    if "~/" in text or "~\\" in text:
        issues.append("tilde-path")
    for marker in _HOME_MARKERS:
        if marker in text:
            issues.append("home-path")
            break
    if _POSIX_ABS.search(text):
        issues.append("absolute-path")
    return issues


def assert_report_text_is_shareable(text: str) -> None:
    """Raise if text contains a path, address, or URL shape."""
    from comfy_bench.errors import ComfyBenchError

    issues = find_privacy_issues(text)
    if issues:
        codes = ", ".join(issues)
        raise ComfyBenchError(
            "refusing to write the report because it contained a local path or address"
            f" ({codes})"
        )
