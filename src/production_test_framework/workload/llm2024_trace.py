# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The LLM inference traces 2024 (release dataset-llm-2024 at :data:`RELEASE_URL`, CC BY 4.0): a
week of requests to a code and a conversation LLM inference service in May 2024, one CSV row
each with its arrival ``TIMESTAMP``, ``ContextTokens`` and ``GeneratedTokens``. They hold no
text, no sessions and no prefix blocks.

:class:`Llm2024Trace` downloads one trace once, checks its SHA-256 and converts it to the Mooncake
format, so that :class:`Llm2024Workload` replays it as a Mooncake trace. Without ``hash_ids``, aiperf
makes each prompt from its own random tokens: the requests share no prefix.
"""

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from production_test_framework.workload.mooncake_workload import MooncakeWorkload
from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "LLM2024_RELEASE",
    "LLM2024_TRACES",
    "DEFAULT_LLM2024_HOME",
    "Llm2024InstallError",
    "Llm2024Trace",
    "Llm2024Workload",
    "mooncake_rows",
]

LLM2024_RELEASE = "dataset-llm-2024"
RELEASE_URL = f"https://github.com/Azure/AzurePublicDataset/releases/download/{LLM2024_RELEASE}"
#: Each trace's file in the release and its SHA-256
LLM2024_TRACES = {
    "llm2024_code": (
        "AzureLLMInferenceTrace_code_1week.csv",
        "71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f",
    ),
    "llm2024_conv": (
        "AzureLLMInferenceTrace_conv_1week.csv",
        "a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941",
    ),
}
DEFAULT_LLM2024_HOME = Path("~/.cache/llm2024-trace").expanduser()
#: Raise when mooncake_rows changes, so that traces already installed are converted again
CONVERSION = 1

_MS = timedelta(milliseconds=1)


class Llm2024InstallError(TraceInstallError):
    """The trace could not be fetched, did not match its checksum, or could not be read."""


def mooncake_rows(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """
    The requests of the trace's CSV *lines*, header first, as Mooncake's: the timestamp in ms from
    the first request's. Raises ValueError, KeyError or TypeError for a malformed one, or one that
    arrives before the request ahead of it.
    """
    start = previous = None
    for row in csv.DictReader(lines):
        arrival = datetime.fromisoformat(row["TIMESTAMP"])
        if previous is None:
            start = arrival
        elif arrival < previous:
            raise ValueError(f"a request at {arrival} arrives after one at {previous}: the trace is not in time order")
        previous = arrival
        yield {
            "timestamp": (arrival - start) // _MS,
            "input_length": int(row["ContextTokens"]),
            "output_length": int(row["GeneratedTokens"]),
        }


@dataclass(frozen=True)
class Llm2024Trace:
    """One of the traces under *root*, in the Mooncake format: downloaded, or read from a local file, once."""

    root: Path = DEFAULT_LLM2024_HOME
    name: str = "llm2024_code"

    def __post_init__(self) -> None:
        if self.name not in LLM2024_TRACES:
            raise ValueError(f"the LLM 2024 release has no {self.name!r} trace; it has {', '.join(LLM2024_TRACES)}")

    @property
    def file_name(self) -> str:
        return LLM2024_TRACES[self.name][0]

    @property
    def url(self) -> str:
        return f"{RELEASE_URL}/{self.file_name}"

    @property
    def sha256(self) -> str:
        return LLM2024_TRACES[self.name][1]

    @property
    def path(self) -> Path:
        """The trace's requests in the Mooncake format."""
        return self.root / LLM2024_RELEASE / self.name / f"{self.name}_mooncake.jsonl"

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256, conversion=CONVERSION)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the trace, check its SHA-256 and convert it; the original is
        not kept. Returns False when already installed. Raises :class:`Llm2024InstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        original = partial_path(self.path.with_name(self.file_name))
        partial = partial_path(self.path)
        label = f"LLM 2024 {self.name} trace"
        try:
            fetch_verified(original, self.url, self.sha256, source, label=label, error=Llm2024InstallError)
            with original.open(encoding="utf-8", newline="") as lines, partial.open("w", encoding="utf-8") as out:
                for row in mooncake_rows(lines):
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
            partial.replace(self.path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Llm2024InstallError(f"could not read the {label}: {exc}") from exc
        finally:
            original.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        mark_installed(self.path, self.sha256, release=LLM2024_RELEASE, trace=self.name, conversion=CONVERSION)
        return True


class Llm2024Workload(MooncakeWorkload):
    """
    An LLM 2024 trace replayed as a Mooncake trace. Its prompts share no prefix, so the report has no
    TTFT by cached tokens.
    """

    workload_name = "LLM 2024"
    prefix_block_tokens = None
