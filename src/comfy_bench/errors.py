"""Errors raised by comfy-bench.

Messages are written for a local terminal. They must not include filesystem
paths, host names, user names, or addresses. Callers redact again before
printing, in case a lower layer included one.
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID = 2


class ComfyBenchError(Exception):
    """A failure the CLI can explain in one message."""

    def __init__(self, message: str, exit_code: int = EXIT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code
