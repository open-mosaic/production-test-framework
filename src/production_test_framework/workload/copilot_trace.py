# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The GitHub Copilot coding agent trace (Azure/AzurePublicDataset, release ghcp-coding-agent-2026,
CC BY 4.0): sampled agent-mode sessions from June 1-7 2026, one JSON record per session, with
each model call's token counts and timing but no text.

:class:`CopilotTrace` downloads one day of the release once and converts its sessions to the rows
:mod:`production_test_framework.workload.session_trace` replays, so that
:func:`~production_test_framework.workload.session_trace.write_sessions` picks the sessions that
fit a server and inference-perf's ``tracelab_trace_replay`` replays them.
"""

import gzip
import json
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "COPILOT_DAYS",
    "COPILOT_RELEASE",
    "DEFAULT_COPILOT_DAY",
    "DEFAULT_COPILOT_HOME",
    "CopilotInstallError",
    "CopilotTrace",
    "tracelab_rows",
]

COPILOT_RELEASE = "ghcp-coding-agent-2026"
RELEASE_URL = f"https://github.com/Azure/AzurePublicDataset/releases/download/{COPILOT_RELEASE}"
#: Each day's archive and its SHA-256, as the release publishes them
COPILOT_DAYS = {
    "2026-06-01": "cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9",
    "2026-06-02": "95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240",
    "2026-06-03": "622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0",
    "2026-06-04": "fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028",
    "2026-06-05": "ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50",
    "2026-06-06": "9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182",
    "2026-06-07": "8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c",
}
#: The smallest day, about 120 MB
DEFAULT_COPILOT_DAY = "2026-06-06"
DEFAULT_COPILOT_HOME = Path("~/.cache/copilot-trace").expanduser()
ROWS_FILE = "tracelab_rows.jsonl.gz"
#: Raise when tracelab_rows changes, so that rows already installed are converted again
CONVERSION = 1


class CopilotInstallError(TraceInstallError):
    """The day's archive could not be fetched, did not match its checksum, or could not be read."""


def _timestamp(value: str) -> datetime:
    """A trace timestamp as a UTC datetime; one without an offset is taken as UTC."""
    moment = datetime.fromisoformat(value.strip())
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def tracelab_rows(session: dict[str, Any]) -> list[dict[str, Any]]:
    """
    *session*'s model calls as TraceLab rows, in the order they started. A call's timestamp is
    when it finished, so it starts ``duration_ms`` before. Its cached prompt tokens become the
    prefix it shares with the previous call, at most that call's prompt: a replayed round reuses
    only the previous round's prompt, not its completion. Calls that record no prompt are left
    out. A session's calls replay as one chain; in the trace they rarely overlap. Raises
    ValueError, TypeError or AttributeError for a malformed session, including one without a
    ``session_id``.
    """
    session_id = session.get("session_id")
    if session_id is None or session_id == "":
        raise ValueError("session has no session_id")
    calls = []
    for turn in session.get("turns") or []:
        for call in turn.get("llm_calls") or []:
            tokens = call.get("tokens") or {}
            prompt = int(tokens.get("prompt") or 0)
            if prompt <= 0 or not call.get("timestamp"):
                continue
            end = _timestamp(call["timestamp"])
            start = end - timedelta(milliseconds=float(call.get("duration_ms") or 0))
            calls.append((start, end, prompt, int(tokens.get("completion") or 0), int(tokens.get("cached") or 0), call))
    calls.sort(key=lambda entry: entry[0])
    rows = []
    previous = 0
    for index, (start, end, prompt, completion, cached, call) in enumerate(calls):
        prefix = min(cached, previous, prompt)
        rows.append(
            {
                "session_id": str(session_id),
                "round_index": index,
                "model": call.get("model"),
                "input_tokens_total": prompt,
                "prefix_tokens": prefix,
                "newly_append_tokens": prompt - prefix,
                "output_tokens": completion,
                "timing_events": [
                    {
                        "event_type": "user_message" if call.get("initiator_type") == "user" else "tool_result",
                        "timestamp": _iso(start),
                    },
                    {"event_type": "text", "timestamp": _iso(end)},
                ],
            }
        )
        previous = prompt
    return rows


def _sessions(archive: BinaryIO) -> Iterator[dict[str, Any]]:
    """The session records of a day's archive, read from its shards without extracting them."""
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith(".jsonl.gz")):
                continue
            shard = tar.extractfile(member)
            if shard is None:
                continue
            with gzip.open(shard, "rt", encoding="utf-8") as lines:
                for line in lines:
                    if line.strip():
                        yield json.loads(line)


@dataclass(frozen=True)
class CopilotTrace:
    """One day of the release under *root*, as TraceLab rows: downloaded, or read from a local archive, once."""

    root: Path = DEFAULT_COPILOT_HOME
    day: str = DEFAULT_COPILOT_DAY

    def __post_init__(self) -> None:
        if self.day not in COPILOT_DAYS:
            raise ValueError(f"the {COPILOT_RELEASE} release has no day {self.day!r}; it has {', '.join(COPILOT_DAYS)}")

    @property
    def archive_name(self) -> str:
        return f"date.{self.day}.tar.gz"

    @property
    def url(self) -> str:
        return f"{RELEASE_URL}/{self.archive_name}"

    @property
    def sha256(self) -> str:
        return COPILOT_DAYS[self.day]

    @property
    def path(self) -> Path:
        """The day's sessions as TraceLab rows, gzipped JSONL."""
        return self.root / COPILOT_RELEASE / self.day / ROWS_FILE

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256, conversion=CONVERSION)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the day's archive, check its SHA-256 and convert its
        sessions to TraceLab rows, skipping malformed ones; the archive is not kept. Returns False
        when already installed. Raises :class:`CopilotInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        archive = partial_path(self.path.with_name(self.archive_name))
        partial = partial_path(self.path)
        try:
            fetch_verified(
                archive, self.url, self.sha256, source, label=f"Copilot trace for {self.day}", error=CopilotInstallError
            )
            sessions = calls = skipped = 0
            with archive.open("rb") as data, gzip.open(partial, "wt", encoding="utf-8") as out:
                for session in _sessions(data):
                    try:
                        rows = tracelab_rows(session)
                    except AttributeError, KeyError, OverflowError, TypeError, ValueError:
                        skipped += 1
                        continue
                    sessions += bool(rows)
                    calls += len(rows)
                    for row in rows:
                        out.write(json.dumps(row) + "\n")
            partial.replace(self.path)
        except (OSError, EOFError, ValueError, tarfile.TarError) as exc:
            raise CopilotInstallError(f"could not read the Copilot trace for {self.day}: {exc}") from exc
        finally:
            archive.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        mark_installed(
            self.path,
            self.sha256,
            release=COPILOT_RELEASE,
            day=self.day,
            conversion=CONVERSION,
            sessions=sessions,
            calls=calls,
            skipped_sessions=skipped,
        )
        return True
