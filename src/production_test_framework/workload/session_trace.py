# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Coding-agent traces replayed session by session. Every trace is kept as gzipped JSONL rows in
the format inference-perf's ``tracelab_trace_replay`` reads: one row per model call, with its
``session_id``, ``round_index``, token counts and ``timing_events``.

:func:`fetch` downloads or copies a trace's published file, and :func:`fetch_verified` checks its
SHA-256 too;
:func:`is_installed` and :func:`mark_installed` keep a marker beside the rows so it is fetched
once. :func:`pick_sessions` picks the sessions whose every call fits a server's context, and
:func:`write_sessions` writes them.
"""

import gzip
import hashlib
import json
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from production_test_framework.workload.harness import HarnessInstallError

__all__ = [
    "PickedSessions",
    "SessionSummary",
    "TraceInstallError",
    "fetch",
    "fetch_verified",
    "installed_marker",
    "is_installed",
    "mark_installed",
    "partial_path",
    "pick_sessions",
    "write_sessions",
]

DOWNLOAD_TIMEOUT = 120.0
CHUNK = 1 << 20


class TraceInstallError(HarnessInstallError):
    """A trace could not be fetched, did not match its checksum, or could not be read."""


def fetch(
    destination: Path,
    url: str,
    source: Path | None = None,
    label: str = "trace",
    error: type[TraceInstallError] = TraceInstallError,
) -> None:
    """Copy *source*, or else download *url*, to *destination*. Raises *error*, naming *label*, when it cannot."""
    try:
        if source:
            shutil.copyfile(source, destination)
        else:
            with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
                response.raise_for_status()
                with destination.open("wb") as sink:
                    for chunk in response.iter_content(CHUNK):
                        sink.write(chunk)
    except (OSError, requests.RequestException) as exc:
        destination.unlink(missing_ok=True)
        raise error(f"could not fetch the {label} from {source or url}: {exc}") from exc


def fetch_verified(
    destination: Path,
    url: str,
    sha256: str,
    source: Path | None = None,
    label: str = "trace",
    error: type[TraceInstallError] = TraceInstallError,
) -> None:
    """
    :func:`fetch` to *destination* and check its SHA-256 against *sha256*. Raises *error*, naming
    *label*, and removes *destination* when either fails.
    """
    fetch(destination, url, source, label, error)
    with destination.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    if digest != sha256:
        destination.unlink()
        raise error(f"{label} from {source or url} has SHA-256 {digest}, not the published {sha256}")


def partial_path(path: Path) -> Path:
    """A file beside *path*, unique to this call, to write before replacing *path* with it."""
    return path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")


def installed_marker(path: Path) -> Path:
    return path.with_name("installed.json")


def is_installed(path: Path, sha256: str, **expected: Any) -> bool:
    """Whether *path* exists and its marker records *sha256* and every value in *expected*."""
    try:
        installed = json.loads(installed_marker(path).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    wanted = {**expected, "sha256": sha256}
    return all(installed.get(key) == value for key, value in wanted.items()) and path.is_file()


def mark_installed(path: Path, sha256: str, **record: Any) -> None:
    """Record *path* as installed from a file with *sha256*, along with *record*."""
    marker = installed_marker(path)
    partial = partial_path(marker)
    partial.write_text(json.dumps({**record, "sha256": sha256}) + "\n", encoding="utf-8")
    partial.replace(marker)


@dataclass
class SessionSummary:
    """What :func:`write_sessions` wrote, and how many sessions the trace has and fit."""

    path: Path
    sessions: int = 0
    rounds: int = 0
    trace_sessions: int = 0
    fitting_sessions: int = 0
    longest_call: int = 0


def _rows(trace: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with gzip.open(trace, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                row = json.loads(line)
                yield str(row.get("session_id")), row


def _call_tokens(row: dict[str, Any]) -> int:
    return int(row.get("input_tokens_total") or 0) + int(row.get("output_tokens") or 0)


@dataclass
class PickedSessions:
    """The rows of the sessions :func:`pick_sessions` picked, and how many sessions the trace has and fit."""

    rows: list[list[dict[str, Any]]]
    trace_sessions: int
    fitting_sessions: int
    longest_call: int


def pick_sessions(trace: Path, max_context: int, sessions: int | None = None) -> PickedSessions:
    """
    The sessions of *trace* whose every call's input and output fit *max_context* tokens:
    *sessions* of them spread evenly over the trace, or all when *sessions* is None, each its rows
    ordered by ``round_index``. Sessions whose calls record no tokens are left out: there is
    nothing in them to replay.
    """
    if sessions is not None and sessions < 0:
        raise ValueError(f"sessions must be None or at least 0, not {sessions}")
    longest: dict[str, int] = {}
    for session, row in _rows(trace):
        longest[session] = max(longest.get(session, 0), _call_tokens(row))
    fitting = [session for session, tokens in longest.items() if 0 < tokens <= max_context]
    if sessions is None:
        chosen = fitting
    else:
        chosen = fitting[:: max(1, len(fitting) // sessions)][:sessions] if sessions else []
    rows: dict[str, list[dict[str, Any]]] = {session: [] for session in chosen}
    for session, row in _rows(trace):
        if session in rows:
            rows[session].append(row)
    return PickedSessions(
        [sorted(rows[session], key=lambda row: int(row.get("round_index") or 0)) for session in chosen],
        trace_sessions=len(longest),
        fitting_sessions=len(fitting),
        longest_call=max((longest[session] for session in chosen), default=0),
    )


def write_sessions(trace: Path, destination: Path, max_context: int, sessions: int | None = None) -> SessionSummary:
    """
    Write to *destination* (gzipped JSONL) the sessions :func:`pick_sessions` picks, each session's
    rows together.
    """
    picked = pick_sessions(trace, max_context, sessions)
    summary = SessionSummary(
        destination,
        sessions=len(picked.rows),
        rounds=sum(map(len, picked.rows)),
        trace_sessions=picked.trace_sessions,
        fitting_sessions=picked.fitting_sessions,
        longest_call=picked.longest_call,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "wt", encoding="utf-8") as out:
        for session in picked.rows:
            for row in session:
                out.write(json.dumps(row) + "\n")
    return summary
