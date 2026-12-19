# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The Alibaba Bailian traces (alibaba-edu/qwen-bailian-usagetraces-anon, Apache-2.0): two hours of
requests to a Qwen serving cluster, one JSON line each with its arrival ``timestamp`` (s),
``input_length``, ``output_length``, ``hash_ids`` (16-token prefix blocks) and the chat it
continues. They hold no text.

:class:`BailianTrace` downloads one trace once, at a pinned commit, checks its SHA-256 and
converts it to the Mooncake format, so that :class:`BailianWorkload` replays it as a Mooncake
trace. aiperf's own ``bailian_trace`` loader joins a chat's requests into one conversation and
sends the earlier turns again before each, but a request's ``input_length`` and ``hash_ids``
already hold them. Converted, each request is sent alone, as recorded.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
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
    "BAILIAN_BLOCK_TOKENS",
    "BAILIAN_COMMIT",
    "BAILIAN_TRACES",
    "DEFAULT_BAILIAN_HOME",
    "DEFAULT_BAILIAN_TRACE",
    "BailianInstallError",
    "BailianTrace",
    "BailianWorkload",
    "mooncake_rows",
]

BAILIAN_COMMIT = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
TRACES_URL = f"https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/{BAILIAN_COMMIT}"
#: Each trace's SHA-256 at :data:`BAILIAN_COMMIT`
BAILIAN_TRACES = {
    "qwen_coder": "3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff",
    "qwen_thinking": "41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906",
    "qwen_traceA": "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17",
    "qwen_traceB": "68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59",
}
DEFAULT_BAILIAN_TRACE = "qwen_coder"
DEFAULT_BAILIAN_HOME = Path("~/.cache/bailian-trace").expanduser()
BAILIAN_BLOCK_TOKENS = 16
#: Raise when mooncake_rows changes, so that traces already installed are converted again
CONVERSION = 1


class BailianInstallError(TraceInstallError):
    """The trace could not be fetched, did not match its checksum, or could not be read."""


def mooncake_rows(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """
    The Bailian requests in *lines* as Mooncake's, with the timestamp in ms. Raises ValueError,
    KeyError or TypeError for a malformed one.
    """
    for line in lines:
        if not line.strip():
            continue
        request = json.loads(line)
        yield {
            "timestamp": round(float(request["timestamp"]) * 1000),
            "input_length": int(request["input_length"]),
            "output_length": int(request["output_length"]),
            "hash_ids": request["hash_ids"],
        }


@dataclass(frozen=True)
class BailianTrace:
    """One of the traces under *root*, in the Mooncake format: downloaded, or read from a local file, once."""

    root: Path = DEFAULT_BAILIAN_HOME
    name: str = DEFAULT_BAILIAN_TRACE

    def __post_init__(self) -> None:
        if self.name not in BAILIAN_TRACES:
            raise ValueError(f"Bailian has no {self.name!r} trace; it has {', '.join(BAILIAN_TRACES)}")

    @property
    def file_name(self) -> str:
        return f"{self.name}_blksz_{BAILIAN_BLOCK_TOKENS}.jsonl"

    @property
    def url(self) -> str:
        return f"{TRACES_URL}/{self.file_name}"

    @property
    def sha256(self) -> str:
        return BAILIAN_TRACES[self.name]

    @property
    def path(self) -> Path:
        """The trace's requests in the Mooncake format."""
        return self.root / BAILIAN_COMMIT[:12] / self.name / f"{self.name}_mooncake.jsonl"

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256, conversion=CONVERSION)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the trace, check its SHA-256 and convert it; the original is
        not kept. Returns False when already installed. Raises :class:`BailianInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        original = partial_path(self.path.with_name(self.file_name))
        partial = partial_path(self.path)
        label = f"Bailian {self.name} trace"
        try:
            fetch_verified(original, self.url, self.sha256, source, label=label, error=BailianInstallError)
            with original.open(encoding="utf-8") as lines, partial.open("w", encoding="utf-8") as out:
                for row in mooncake_rows(lines):
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
            partial.replace(self.path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise BailianInstallError(f"could not read the {label}: {exc}") from exc
        finally:
            original.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        mark_installed(self.path, self.sha256, commit=BAILIAN_COMMIT, trace=self.name, conversion=CONVERSION)
        return True


class BailianWorkload(MooncakeWorkload):
    """
    A Bailian trace replayed as a Mooncake trace: *aiperf_options* also set ``isl_block_size`` to
    :data:`BAILIAN_BLOCK_TOKENS`. TTFT by cached tokens keeps Mooncake's split at 512 tokens: most
    hits are longer than a 16-token block, if only for a system prompt.
    """

    workload_name = "Bailian"
