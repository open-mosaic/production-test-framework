# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The Mooncake FAST'25 traces (kvcache-ai/Mooncake, FAST25-release, Apache-2.0): an hour of
requests to Kimi, one JSON line each with its arrival ``timestamp`` (ms), ``input_length``,
``output_length`` and ``hash_ids``, the 512-token prefix blocks it shares with other requests.
They hold no text and no sessions.

:class:`MooncakeTrace` fetches one trace once, at a pinned commit, and checks its SHA-256.
:class:`MooncakeWorkload` replays it at its recorded timestamps with aiperf's ``mooncake_trace``
loader, which synthesizes prompts that share prefixes as the hash ids say, and scores the run as
AgentX's. :func:`trace_window` counts what a window of it replays on a server,
:func:`window_for_load` finds the window and speed that send a given load of prompt tokens, and
:func:`expected_hit_rate` estimates the share of those prompts' tokens that prefill workers with GPU
caches and a Mooncake store of given sizes hit.
"""

import json
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from production_test_framework.vllm.mooncake_store import EVICTION_RATIO, HIGH_WATERMARK
from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "DEFAULT_MOONCAKE_HOME",
    "DEFAULT_MOONCAKE_TRACE",
    "MOONCAKE_COMMIT",
    "MOONCAKE_TRACES",
    "MooncakeInstallError",
    "MooncakeTrace",
    "MooncakeWorkload",
    "ExpectedHitRate",
    "TraceWindow",
    "expected_hit_rate",
    "prefill_hits",
    "replay_at_speed",
    "replayed_requests",
    "trace_window",
    "window_for_load",
]

MOONCAKE_COMMIT = "7472d4eafd1d9d10fd0c73d67c1530576a4b3892"
TRACES_URL = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{MOONCAKE_COMMIT}/FAST25-release/traces"
#: Each trace's SHA-256 at :data:`MOONCAKE_COMMIT`
MOONCAKE_TRACES = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    "synthetic": "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131",
}
DEFAULT_MOONCAKE_TRACE = "conversation"
DEFAULT_MOONCAKE_HOME = Path("~/.cache/mooncake-trace").expanduser()

#: The tokens of one of a trace's ``hash_ids``
BLOCK_TOKENS = 512


class MooncakeInstallError(TraceInstallError):
    """The trace could not be fetched or did not match its checksum."""


@dataclass(frozen=True)
class MooncakeTrace:
    """One of the traces under *root*: downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_MOONCAKE_HOME
    name: str = DEFAULT_MOONCAKE_TRACE

    def __post_init__(self) -> None:
        if self.name not in MOONCAKE_TRACES:
            raise ValueError(f"Mooncake has no {self.name!r} trace; it has {', '.join(MOONCAKE_TRACES)}")

    @property
    def file_name(self) -> str:
        return f"{self.name}_trace.jsonl"

    @property
    def url(self) -> str:
        return f"{TRACES_URL}/{self.file_name}"

    @property
    def sha256(self) -> str:
        return MOONCAKE_TRACES[self.name]

    @property
    def path(self) -> Path:
        return self.root / MOONCAKE_COMMIT[:12] / self.name / self.file_name

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the trace, and check its SHA-256. Returns False when
        already installed. Raises :class:`MooncakeInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(self.path)
        try:
            fetch_verified(
                partial, self.url, self.sha256, source, label=f"Mooncake {self.name} trace", error=MooncakeInstallError
            )
            partial.replace(self.path)
        finally:
            partial.unlink(missing_ok=True)
        mark_installed(self.path, self.sha256, commit=MOONCAKE_COMMIT, trace=self.name)
        return True


@dataclass
class TraceWindow:
    """
    The requests of a trace that arrive in a window, those of them a server takes, those of these
    capped, and the prompt tokens of those it takes.
    """

    requests: int = 0
    replayed: int = 0
    capped: int = 0
    span_s: float = 0.0
    prompt_tokens: int = 0


def _requests(trace: Path) -> Iterator[dict[str, Any]]:
    with trace.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def _arrives(request: dict[str, Any], start_ms: int, end_ms: int | None) -> bool:
    timestamp = int(request["timestamp"])
    return timestamp >= start_ms and (end_ms is None or timestamp <= end_ms)


def _fits(request: dict[str, Any], max_isl: int | None) -> bool:
    return max_isl is None or int(request["input_length"]) <= max_isl


def trace_window(
    trace: Path,
    start_ms: int = 0,
    end_ms: int | None = None,
    max_isl: int | None = None,
    max_osl: int | None = None,
) -> TraceWindow:
    """
    Count the requests of *trace* that arrive from *start_ms* to *end_ms*, inclusive, and those of
    them with ``input_length`` at most *max_isl*, the ones aiperf replays, and their prompt tokens;
    *capped* are those of these whose ``output_length`` is over *max_osl*. *span_s* is when the last
    request of the trace arrives. Raises OSError or ValueError for an unreadable trace.
    """
    window = TraceWindow()
    for request in _requests(trace):
        window.span_s = max(window.span_s, int(request["timestamp"]) / 1000)
        if _arrives(request, start_ms, end_ms):
            window.requests += 1
            if _fits(request, max_isl):
                window.replayed += 1
                window.prompt_tokens += int(request.get("input_length") or 0)
                window.capped += max_osl is not None and int(request.get("output_length") or 0) > max_osl
    return window


def replay_at_speed(trace: Path, start_ms: int, end_ms: int | None, speed: float, out: Path) -> int | None:
    """
    Write to *out* the requests of *trace* that arrive from *start_ms* to *end_ms*, inclusive, sent
    *speed* times as fast: each one's time from *start_ms*, divided by *speed* and rounded down, is
    its new ``timestamp``. Returns the window's end in *out* the same way, or None for no end.
    Raises OSError or ValueError for an unreadable trace.
    """

    def scaled(ms: int) -> int:
        return int((ms - start_ms) / speed)

    with out.open("w", encoding="utf-8") as lines:
        for request in replayed_requests(trace, start_ms, end_ms):
            lines.write(json.dumps({**request, "timestamp": scaled(int(request["timestamp"]))}) + "\n")
    return None if end_ms is None else scaled(end_ms)


def window_for_load(
    trace: Path, start_ms: int, duration_s: float, tokens_per_s: float, max_isl: int | None = None
) -> tuple[int, float]:
    """
    The end, in ms, of the window from *start_ms* whose replayed requests (``input_length`` at most
    *max_isl*) hold *tokens_per_s* times *duration_s* prompt tokens, and the speed that replays that
    window in *duration_s*. The trace is read only as far as that end. Raises ValueError when the
    trace holds fewer tokens from *start_ms*, when its first request there alone holds more, or
    when its requests are out of time order, and OSError or ValueError for an unreadable trace.
    """
    need, total, last = tokens_per_s * duration_s, 0, start_ms
    for request in replayed_requests(trace, start_ms, None, max_isl):
        timestamp = int(request["timestamp"])
        if timestamp < last:
            raise ValueError(f"{trace.name} is out of time order at {timestamp} ms")
        total, last = total + int(request["input_length"]), timestamp
        if total >= need:
            if timestamp == start_ms:
                raise ValueError(
                    f"{tokens_per_s:g} prompt tokens/s over {duration_s:g} s is less than the first request of "
                    f"{trace.name} from {start_ms} ms"
                )
            return timestamp, (timestamp - start_ms) / (duration_s * 1000)
    raise ValueError(
        f"{trace.name} holds {total:,} prompt tokens from {start_ms} ms, fewer than the {need:,.0f} of "
        f"{tokens_per_s:g} tokens/s over {duration_s:g} s"
    )


@dataclass
class ExpectedHitRate:
    """The prompt tokens of a replay, and those found in the prefill workers' GPU caches and in the Mooncake store."""

    prompt_tokens: int = 0
    gpu_tokens: int = 0
    store_tokens: int = 0

    @property
    def gpu(self) -> float | None:
        return self._share(self.gpu_tokens)

    @property
    def store(self) -> float | None:
        """Of all the prompt tokens, as :attr:`gpu`, so the two add up to :attr:`total`."""
        return self._share(self.store_tokens)

    @property
    def total(self) -> float | None:
        return self._share(self.gpu_tokens + self.store_tokens)

    def _share(self, tokens: int) -> float | None:
        return tokens / self.prompt_tokens if self.prompt_tokens else None


class _LruBlocks:
    """The blocks a cache holds: above *limit* blocks it evicts the least recently used, down to *keep*."""

    def __init__(self, limit: float, keep: float | None = None) -> None:
        self.limit = limit
        self.keep = limit if keep is None else keep
        self.blocks: OrderedDict[int, None] = OrderedDict()

    def leading(self, blocks: list[int], start: int = 0) -> int:
        """Where the blocks held in a row from *start* end in *blocks*."""
        end = start
        while end < len(blocks) and blocks[end] in self.blocks:
            end += 1
        return end

    def add(self, blocks: Iterable[int]) -> None:
        for block in blocks:
            self.blocks[block] = None
            self.blocks.move_to_end(block)
        if len(self.blocks) > self.limit:
            while len(self.blocks) > self.keep:
                self.blocks.popitem(last=False)


def replayed_requests(
    trace: Path, start_ms: int = 0, end_ms: int | None = None, max_isl: int | None = None
) -> Iterator[dict[str, Any]]:
    """The requests :func:`trace_window` counts as replayed, in the trace's order."""
    return (r for r in _requests(trace) if _arrives(r, start_ms, end_ms) and _fits(r, max_isl))


def prefill_hits(
    requests: Iterable[dict[str, Any]],
    *,
    prefill_workers: int,
    gpu_cache_tokens: float,
    store_cache_tokens: float = 0,
    block_tokens: int = BLOCK_TOKENS,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """
    Each of *requests*, and the tokens its prompt starts with that the prefill worker a round robin
    router sends it to finds in its GPUs' cache, then in them or the store, as
    :func:`expected_hit_rate` says. Raises ValueError as it does.
    """
    if prefill_workers < 1 or gpu_cache_tokens < 0 or store_cache_tokens < 0:
        raise ValueError("a prefix cache hit replay needs at least 1 prefill worker, and no negative cache size")
    return _prefill_hits(requests, prefill_workers, gpu_cache_tokens, store_cache_tokens, block_tokens)


def _prefill_hits(
    requests: Iterable[dict[str, Any]],
    prefill_workers: int,
    gpu_cache_tokens: float,
    store_cache_tokens: float,
    block_tokens: int,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    gpus = [_LruBlocks(gpu_cache_tokens / block_tokens) for _ in range(prefill_workers)]
    limit = HIGH_WATERMARK * store_cache_tokens / block_tokens
    store = _LruBlocks(limit, keep=limit * (1 - EVICTION_RATIO))
    for index, request in enumerate(requests):
        length = int(request["input_length"])
        gpu = gpus[index % prefill_workers]
        blocks = request.get("hash_ids") or []
        in_gpu = gpu.leading(blocks)
        in_store = store.leading(blocks, in_gpu)
        # The last block is seldom full, and vLLM always computes a prompt's last token
        gpu_tokens, cached_tokens = (max(0, min(n * block_tokens, length - 1)) for n in (in_gpu, in_store))
        # vLLM evicts a prompt's last blocks before its first; the store, the first it was sent
        gpu.add(reversed(blocks))
        store.add(blocks)
        yield request, gpu_tokens, cached_tokens


def expected_hit_rate(
    trace: Path,
    start_ms: int = 0,
    end_ms: int | None = None,
    max_isl: int | None = None,
    *,
    prefill_workers: int,
    gpu_cache_tokens: float,
    store_cache_tokens: float = 0,
    block_tokens: int = BLOCK_TOKENS,
) -> ExpectedHitRate:
    """
    Estimate the prefix cache hit rate of the requests :func:`trace_window` counts as replayed, on
    *prefill_workers* behind a round robin router. Each worker's GPUs hold *gpu_cache_tokens*, and
    the Mooncake store the workers share *store_cache_tokens*, its whole capacity: 0 for no store.
    ``math.inf`` is no limit. The trace's ``hash_ids`` are *block_tokens* each.

    A request looks for the blocks its prompt starts with in its worker's cache, then in the store for
    the rest, and leaves all of its blocks in both. Both evict the least recently used blocks. It leaves
    out time: that a busy server starts requests before earlier ones are saved, and that the store keeps
    the blocks read in the last lease. Raises OSError or ValueError for an unreadable trace, and
    ValueError for no prefill worker or a negative size.
    """
    rate = ExpectedHitRate()
    hits = prefill_hits(
        replayed_requests(trace, start_ms, end_ms, max_isl),
        prefill_workers=prefill_workers,
        gpu_cache_tokens=gpu_cache_tokens,
        store_cache_tokens=store_cache_tokens,
        block_tokens=block_tokens,
    )
    for request, gpu_tokens, cached_tokens in hits:
        rate.prompt_tokens += int(request["input_length"])
        rate.gpu_tokens += gpu_tokens
        rate.store_tokens += cached_tokens - gpu_tokens
    return rate


class MooncakeWorkload(AgentxWorkload):
    """
    A Mooncake trace replayed and scored as an AgentX run: *aiperf_options* name it as
    ``input_file`` with ``custom_dataset_type: mooncake_trace`` and no scenario.
    """

    workload_name = "Mooncake"
    has_sessions = False
    prefix_block_tokens = BLOCK_TOKENS
