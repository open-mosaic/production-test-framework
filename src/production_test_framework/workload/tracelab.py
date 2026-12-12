# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The TraceLab coding-agent trace (https://github.com/uw-syfi/TraceLab, CC BY 4.0): real Claude
Code and Codex sessions, one JSONL row per model call, with token counts and timing but no text.

:class:`TraceLabTrace` downloads a pinned release of it once. Its rows are already in the format
:mod:`production_test_framework.workload.session_trace` replays; :func:`write_sessions` and
:class:`SessionSummary` are re-exported from there.
"""

from dataclasses import dataclass
from pathlib import Path

from production_test_framework.workload.session_trace import (
    SessionSummary,
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
    write_sessions,
)

__all__ = [
    "DEFAULT_TRACELAB_HOME",
    "TRACELAB_RELEASE",
    "SessionSummary",
    "TraceLabInstallError",
    "TraceLabTrace",
    "write_sessions",
]

TRACELAB_RELEASE = "v0.0.2"
TRACE_FILE = "syfi_coding_trace.jsonl.gz"
TRACE_URL = f"https://github.com/uw-syfi/TraceLab/releases/download/{TRACELAB_RELEASE}/{TRACE_FILE}"
TRACE_SHA256 = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"
DEFAULT_TRACELAB_HOME = Path("~/.cache/tracelab").expanduser()


class TraceLabInstallError(TraceInstallError):
    """The trace could not be fetched or did not match its checksum; the message says which."""


@dataclass(frozen=True)
class TraceLabTrace:
    """The release's trace under *root*: downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_TRACELAB_HOME
    release: str = TRACELAB_RELEASE
    url: str = TRACE_URL
    sha256: str = TRACE_SHA256

    @property
    def path(self) -> Path:
        return self.root / self.release / TRACE_FILE

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the release's trace, and check its SHA-256; returns False
        when already installed. Raises :class:`TraceLabInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(self.path)
        fetch_verified(partial, self.url, self.sha256, source, label="TraceLab trace", error=TraceLabInstallError)
        partial.replace(self.path)
        mark_installed(self.path, self.sha256, release=self.release)
        return True
