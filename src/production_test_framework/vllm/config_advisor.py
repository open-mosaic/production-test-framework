# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Advice on a disaggregated vLLM layout for a Mooncake trace replay: how many prefill and decode
workers, at which tensor parallel size, so that the cluster keeps up without saturating.

It replays the trace's requests (a :class:`Replay`) in a model of the servers. Each prefill worker takes its requests
first in, first out, and computes the prompt tokens its prefix cache and the Mooncake store do not
hold, at a speed in tokens a second per GPU; each decode worker then holds a request's KV cache for
its output tokens at an inter-token time, which may grow with the requests it holds. Across hosts,
a :class:`Network` adds each KV cache's time to reach decode and keeps the hosts' links within a
target. :class:`Speeds` come from runs, by :func:`calibrate`, at the tensor parallel sizes they ran
(:meth:`Speeds.combined` joins them), from a quick test of the cluster
(:mod:`~production_test_framework.vllm.speed_probe`), or are assumed before either with
:func:`assumed_speeds`.

:func:`advise` takes the cluster, the KV cache pool a worker gets at each tensor parallel size
(:func:`kv_pool_tokens` estimates it from the model and the GPUs), the speeds and the requests, and
returns the layout with the fewest GPUs that meets :class:`Targets`. When none does, it says how
much slower the trace must be replayed for one to. :func:`rank_layouts` instead ranks the layouts
that give each host to prefill or to decode by how much faster than recorded each replays the
trace within the targets, for each of its GPUs. :func:`rate_requests` makes the requests of a
fixed-rate load, such as inference-perf's stages or MLPerf's Server scenario, to rank layouts for
it too: by the highest rate each keeps up with. :func:`rank_session_layouts` ranks them for agents'
sessions (:func:`session_calls`), each call sent when the previous one is answered and its pause
is over: by the most sessions at once each keeps up with.
"""

import collections
import functools
import heapq
import itertools
import math
import random
import statistics
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from production_test_framework.agentx.server_metrics import WorkerKvStats
from production_test_framework.vllm.model_fit import ModelFootprint, gpu_overhead_bytes, kv_room_bytes
from production_test_framework.workload.mooncake_workload import BLOCK_TOKENS, prefill_hits

__all__ = [
    "Advice",
    "Calibration",
    "Cluster",
    "GPU_SPECS",
    "Forecast",
    "Layout",
    "Network",
    "Option",
    "PrefillForecast",
    "Replay",
    "SessionCall",
    "Speeds",
    "Targets",
    "advise",
    "assumed_speeds",
    "calibrate",
    "forecast_decode",
    "forecast_prefill",
    "kv_pool_tokens",
    "rank_layouts",
    "rank_session_layouts",
    "rate_requests",
    "session_calls",
    "session_requests",
]

#: The most a replay is slowed down to find a layout that keeps up
MAX_SLOW_DOWN = 100.0
#: The most sessions at once :func:`rank_session_layouts` tries
MAX_SESSIONS = 256
#: Sessions replayed for each slot: twice as many as at once keep the load steady while the later ones start
SESSIONS_PER_SLOT = 2
#: How much fuller decode's KV cache got than the forecast said, at most, on the runs checked
DECODE_KV_FACTOR = 1.3
#: How much longer a prefill worker takes to compute a prompt, for each KV cache push it has in flight,
#: than a speed test timed it alone: fitted on 10 runs of two clusters pushing over RDMA (over TCP: 0.2)
PUSH_SLOWDOWN = 0.14
#: The most the pushes slow a prompt down, however many fly: fitted with :data:`PUSH_SLOWDOWN` on 20 runs
#: of one cluster, 15 of them then within 15% of the prefill speed measured
MAX_PUSH_SLOWDOWN = 1.3
#: How much longer a decode worker of a disaggregated layout takes a token than a speed test timed it
#: alone, at the same requests held: it also takes in KV cache pushes and starts new requests. Fitted on
#: the same runs: every one that kept decode's KV cache within its target then within 15%
DECODE_SLOWDOWN = 1.3

#: Dense BF16 FLOPs a second and memory bytes a second of a GPU, by gpu_economics sku, from the
#: makers' data sheets; for :func:`assumed_speeds`. RTX PRO 2000 Blackwell's is its 545 sparse FP4
#: TOPS over 8, which runs Qwen3-8B's prefill at about the speed calibrated on it.
GPU_SPECS: dict[str, tuple[float, float]] = {
    "rtx-pro-2000-blackwell": (68e12, 288e9),
    "rtx-pro-6000-blackwell": (500e12, 1792e9),
    "h100": (989e12, 3.35e12),
    "b200": (2.25e15, 8e12),
}


class Replay:
    """
    Requests of a trace in arrival order, with a Mooncake store of *store_cache_tokens* (0: none),
    and the prompt tokens prefill computes for each on a given number of workers and cache size,
    found once: they do not depend on the speeds or the timing. Their ``hash_ids`` name blocks of
    *block_tokens*.
    """

    def __init__(
        self, requests: Iterable[Mapping[str, Any]], store_cache_tokens: float = 0, block_tokens: int = BLOCK_TOKENS
    ) -> None:
        self.requests = sorted(requests, key=lambda r: float(r["timestamp"]))
        first = float(self.requests[0]["timestamp"]) if self.requests else 0.0
        self.arrival_s = [(float(r["timestamp"]) - first) / 1000 for r in self.requests]
        self.prompt_tokens = [int(r["input_length"]) for r in self.requests]
        self.output_tokens = [int(r["output_length"]) for r in self.requests]
        self.store_cache_tokens = store_cache_tokens
        self.block_tokens = block_tokens
        self._computed: dict[tuple[int, float], list[int]] = {}

    def computed(self, workers: int, cache_tokens: float) -> list[int]:
        """Each request's prompt tokens not in its worker's prefix cache or the store."""
        key = (workers, cache_tokens)
        if key not in self._computed:
            hits = prefill_hits(
                self.requests,
                prefill_workers=workers,
                gpu_cache_tokens=cache_tokens,
                store_cache_tokens=self.store_cache_tokens,
                block_tokens=self.block_tokens,
            )
            self._computed[key] = [
                length - cached for length, (*_, cached) in zip(self.prompt_tokens, hits, strict=True)
            ]
        return self._computed[key]

    def span_s(self, slow_down: float = 1.0) -> float:
        """Seconds from the first request's arrival to the last's, at *slow_down* times the trace's timing."""
        return self.arrival_s[-1] * slow_down if self.arrival_s else 0.0


@dataclass(frozen=True)
class Cluster:
    """Hosts of *gpus_per_host* GPUs each; a worker's GPUs are on one host."""

    hosts: int
    gpus_per_host: int


@dataclass(frozen=True)
class Speeds:
    """
    Prompt tokens a prefill worker computes a second, and a decode worker's seconds between two
    tokens, by the tensor parallel size each was measured at; assumed speeds, not *measured*, are
    for one GPU and taken to grow with the GPUs (decode reads each GPU's share of the weights for
    every token). Measured ones do not grow that way where the GPUs talk over PCIe, so between two
    sizes measured a worker's speed is interpolated on a log scale, below the smallest it is scaled
    with the GPUs, which errs slow, and above the largest it is that size's: more GPUs are not taken
    to help until a run shows they do.
    *decode_kv_factor* is how much fuller decode's KV cache gets than :func:`forecast_decode` says,
    as requests reach decode more bunched than one prefill at a time lets them; None when not
    measured, for :data:`DECODE_KV_FACTOR`. *decode_by_load*, where a probe measured it, is a decode
    worker's seconds between two tokens by the requests it holds, by tensor parallel size.
    *pushes_counted* are the sizes whose prefill speed was calibrated on a run, so already counts
    its KV cache pushes; the forecast slows the others while they push (:data:`PUSH_SLOWDOWN`), as
    a speed test or a data sheet times prefill alone. *decode_counted* are the sizes whose decode
    speed was calibrated on a run; the others' are slowed by :data:`DECODE_SLOWDOWN`, as a speed
    test or a data sheet times decode alone.
    """

    prefill_tokens_per_s: Mapping[int, float]
    inter_token_s: Mapping[int, float]
    decode_kv_factor: float | None = None
    measured: bool = True
    decode_by_load: Mapping[int, Mapping[int, float]] = field(default_factory=dict)
    pushes_counted: frozenset[int] = frozenset()
    decode_counted: frozenset[int] = frozenset()

    def prefill_at(self, tensor_parallel: int) -> float:
        """A prefill worker's prompt tokens a second at *tensor_parallel*."""
        return _speed_at(self.prefill_tokens_per_s, tensor_parallel, grows=not self.measured)

    def push_slowdown_at(self, tensor_parallel: int) -> float:
        """
        0 where prefill's speed at *tensor_parallel* comes only from sizes calibrated on a run; else
        :data:`PUSH_SLOWDOWN`.
        """
        sizes = _sizes_read(self.prefill_tokens_per_s, tensor_parallel)
        return 0.0 if self.pushes_counted.issuperset(sizes) else PUSH_SLOWDOWN

    def decode_slowdown_at(self, tensor_parallel: int) -> float:
        """
        1 where decode's speed at *tensor_parallel* comes only from sizes calibrated on a run; else
        :data:`DECODE_SLOWDOWN`.
        """
        sizes = _sizes_read(self.inter_token_s, tensor_parallel)
        return 1.0 if self.decode_counted.issuperset(sizes) else DECODE_SLOWDOWN

    def inter_token_at(self, tensor_parallel: int) -> float:
        """A decode worker's seconds between two tokens at *tensor_parallel*."""
        tokens_per_s = {tp: 1 / seconds for tp, seconds in self.inter_token_s.items()}
        return 1 / _speed_at(tokens_per_s, tensor_parallel, grows=not self.measured)

    def inter_token_by_load(self, tensor_parallel: int) -> Callable[[int], float]:
        """
        A decode worker's seconds between two tokens at *tensor_parallel*, by the requests it holds:
        on the probe's curve where one was measured at that size, else :meth:`inter_token_at`.
        """
        if curve := self.decode_by_load.get(tensor_parallel):
            return _curve(curve)
        seconds = self.inter_token_at(tensor_parallel)
        return lambda _held: seconds

    def decode_step_at(self, tensor_parallel: int) -> Callable[[int], float]:
        """
        A decode worker's seconds a token at *tensor_parallel* in a disaggregated layout, by the
        requests it holds: :meth:`inter_token_by_load` slowed as :meth:`decode_slowdown_at` says.
        """
        step_s, slowdown = self.inter_token_by_load(tensor_parallel), self.decode_slowdown_at(tensor_parallel)
        return functools.cache(lambda held: slowdown * step_s(held))

    def overlaid(self, over: Speeds) -> Speeds:
        """
        These speeds with *over*'s at the sizes it measured, its decode KV cache factor, and these
        decode-by-load curves only at the sizes where *over* did not measure decode.
        """
        return Speeds(
            {**self.prefill_tokens_per_s, **over.prefill_tokens_per_s},
            {**self.inter_token_s, **over.inter_token_s},
            over.decode_kv_factor,
            decode_by_load={
                **{tp: curve for tp, curve in self.decode_by_load.items() if tp not in over.inter_token_s},
                **over.decode_by_load,
            },
            pushes_counted=self.pushes_counted.difference(over.prefill_tokens_per_s) | over.pushes_counted,
            decode_counted=self.decode_counted.difference(over.inter_token_s) | over.decode_counted,
        )

    @property
    def kv_factor(self) -> float:
        return DECODE_KV_FACTOR if self.decode_kv_factor is None else self.decode_kv_factor

    @staticmethod
    def combined(speeds: Iterable[Speeds]) -> Speeds:
        """
        The measured *speeds* of several runs as one: at each size, the mean of the runs measured
        at it, and the largest decode KV cache factor measured. A size's prefill counts its pushes
        if every one that measured it did.
        """
        speeds = list(speeds)

        def mean(by_size: Callable[[Speeds], Mapping[int, float]]) -> dict[int, float]:
            sizes = sorted({tp for s in speeds for tp in by_size(s)})
            return {tp: statistics.fmean(by_size(s)[tp] for s in speeds if tp in by_size(s)) for tp in sizes}

        factors = [s.decode_kv_factor for s in speeds if s.decode_kv_factor is not None]
        prefill = mean(lambda s: s.prefill_tokens_per_s)
        decode = mean(lambda s: s.inter_token_s)
        return Speeds(
            prefill,
            decode,
            max(factors, default=None),
            decode_by_load={tp: curve for s in speeds for tp, curve in s.decode_by_load.items()},
            pushes_counted=frozenset(
                tp for tp in prefill if all(tp in s.pushes_counted for s in speeds if tp in s.prefill_tokens_per_s)
            ),
            decode_counted=frozenset(
                tp for tp in decode if all(tp in s.decode_counted for s in speeds if tp in s.inter_token_s)
            ),
        )


def _speed_at(by_size: Mapping[int, float], tensor_parallel: int, *, grows: bool) -> float:
    """
    A worker's speed at *tensor_parallel* from *by_size*'s: interpolated on a log scale between two
    sizes, scaled with the GPUs below the smallest, and above the largest scaled too when it *grows*,
    else the largest's.
    """
    sizes = _sizes_read(by_size, tensor_parallel)
    if len(sizes) == 2:
        low, high = sizes
        share = math.log(tensor_parallel / low) / math.log(high / low)
        return by_size[low] ** (1 - share) * by_size[high] ** share
    (size,) = sizes
    return by_size[size] * tensor_parallel / size if size > tensor_parallel or grows else by_size[size]


def _sizes_read(sizes: Collection[int], tensor_parallel: int) -> tuple[int, ...]:
    """
    The *sizes* a speed at *tensor_parallel* comes from: that size, else the two around it, else the
    nearest.
    """
    if tensor_parallel in sizes:
        return (tensor_parallel,)
    below = [tp for tp in sizes if tp < tensor_parallel]
    above = [tp for tp in sizes if tp > tensor_parallel]
    if below and above:
        return max(below), min(above)
    return (min(above) if above else max(below),)


def _curve(curve: Mapping[int, float]) -> Callable[[int], float]:
    """
    The curve through *curve*'s points: linear between two points, the first's value below them,
    and past the last on the line through the last two, never falling.
    """
    points = sorted(curve.items())

    def at(held: int) -> float:
        if len(points) == 1 or held <= points[0][0]:
            return points[0][1]
        for (low, low_s), (high, high_s) in itertools.pairwise(points):
            if held <= high:
                return low_s + (high_s - low_s) * (held - low) / (high - low)
        (low, low_s), (high, high_s) = points[-2:]
        return high_s + max(0.0, high_s - low_s) * (held - high) / (high - low)

    return at


@dataclass(frozen=True)
class Network:
    """
    What moves the KV cache from prefill's hosts to decode's: the bytes a second a host's link
    carries, as a probe measured it, and the KV cache bytes a prompt token takes, all its GPUs'.
    *push_by_load*, where the push probe measured it, is a request's seconds a byte of KV cache to
    reach its decode worker by the pushes in flight to that worker, by ``(prefill tensor parallel
    size, decode tensor parallel size)``: vLLM pushes it in pieces of a KV cache block, one layer, one
    decode GPU, much slower than the link carries large messages.
    """

    bytes_per_s: float
    kv_bytes_per_token: float
    push_by_load: Mapping[tuple[int, int], Mapping[int, float]] = field(default_factory=dict)

    def transfer_s(self, replay: Replay) -> list[float]:
        """Each request's seconds to send its prompt's KV cache to decode, alone on the link."""
        return [tokens * self.kv_bytes_per_token / self.bytes_per_s for tokens in replay.prompt_tokens]

    def push_s_per_byte(self, prefill_tp: int, decode_tp: int) -> Callable[[int], float]:
        """
        A request's seconds a byte to push its KV cache from a prefill worker at *prefill_tp* to a
        decode worker at *decode_tp*, by the pushes in flight to that worker, itself included: on the
        push probe's curve for that pair, else for the same decode size (the pieces' size follows it),
        else the link's bytes a second shared by the pushes.
        """
        curve = self.push_by_load.get((prefill_tp, decode_tp)) or next(
            (curve for (_, tp), curve in sorted(self.push_by_load.items()) if tp == decode_tp), None
        )
        if curve:
            return _curve(curve)
        return lambda flying: flying / self.bytes_per_s


class _Pushes:
    """
    The KV caches pushed to *workers* decode workers, a request to each in turn, of *tokens* each:
    those not in its worker's prefix cache. Each takes its bytes times *seconds_per_byte* at the
    pushes in flight to its worker when it starts. Each push a prefill worker still has in flight
    when it starts a prompt makes that prompt compute longer by *compute_slowdown* of its time alone,
    up to :data:`MAX_PUSH_SLOWDOWN` times.
    """

    def __init__(
        self,
        workers: int,
        tokens: Sequence[int],
        seconds_per_byte: Callable[[int], float],
        kv_bytes_per_token: float,
        compute_slowdown: float,
    ) -> None:
        self.workers = workers
        self.tokens = tokens
        self.seconds_per_byte = functools.cache(seconds_per_byte)
        self.kv_bytes_per_token = kv_bytes_per_token
        self.compute_slowdown = compute_slowdown
        self.flying: list[list[tuple[float, float]]] = [[] for _ in range(workers)]

    def slowdown(self, flying: int) -> float:
        """How many times longer a prompt computes with *flying* pushes in flight than alone."""
        return min(1 + self.compute_slowdown * flying, MAX_PUSH_SLOWDOWN)

    def end(self, index: int, start: float, settled: float) -> float:
        """
        When request *index*'s KV cache reaches decode, pushed from *start*; pushes that end by
        *settled*, before any later request leaves prefill, are forgotten.
        """
        flying = self.flying[index % self.workers]
        flying[:] = [push for push in flying if push[1] > settled]
        load = 1 + sum(begin <= start < end for begin, end in flying)
        end = start + self.tokens[index] * self.kv_bytes_per_token * self.seconds_per_byte(load)
        flying.append((start, end))
        return end


@dataclass(frozen=True)
class Targets:
    """
    How busy prefill, how full decode's KV cache and how busy a host's link to the others may get,
    and the prefill queue allowed, if any.
    """

    max_prefill_busy: float = 0.8
    max_decode_kv: float = 0.8
    max_prefill_queue_s: float | None = None
    max_link_busy: float = 0.8


@dataclass(frozen=True)
class Layout:
    prefill_tp: int
    prefill_workers: int
    decode_tp: int
    decode_workers: int

    @property
    def prefill_gpus(self) -> int:
        return self.prefill_tp * self.prefill_workers

    @property
    def decode_gpus(self) -> int:
        return self.decode_tp * self.decode_workers

    @property
    def gpus(self) -> int:
        return self.prefill_gpus + self.decode_gpus


@dataclass(frozen=True)
class PrefillForecast:
    """
    The prefill workers over a replay: the prompt tokens and those they compute, each request's
    time queued, how busy the busiest worker is over the time requests arrive (above 1 it falls
    behind), and when each request leaves prefill, in seconds from the first arrival: when its KV
    cache reaches decode, where the forecast pushed it.
    """

    prompt_tokens: int
    computed_tokens: int
    queue_s: Sequence[float]
    busy: float
    done_s: Sequence[float] = field(repr=False)

    @property
    def queue_mean_s(self) -> float:
        return statistics.fmean(self.queue_s) if self.queue_s else 0.0


@dataclass(frozen=True)
class Advice:
    """
    The layout :func:`advise` found, with its prefill forecast and decode's fullest KV cache, at
    *slow_down* times the trace's own timing (1: as recorded); no layout when none meets the targets
    even at :data:`MAX_SLOW_DOWN`.
    """

    layout: Layout | None
    prefill: PrefillForecast | None = None
    decode_kv_peak: float | None = None
    slow_down: float = 1.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Forecast:
    """
    A layout's forecast at one replay speed: how busy its busiest prefill worker is, how long a
    request queues for prefill on average, decode's fullest KV cache as a share of its pool, and how
    busy the busiest host's link is (0 on a single host).
    """

    prefill_busy: float
    prefill_queue_s: float
    decode_kv: float
    link_busy: float = 0.0

    def limit(self, targets: Targets) -> str:
        """What the layout runs into first: the one of prefill, decode's KV cache and the link closest to its target."""
        shares = {
            "prefill": self.prefill_busy / targets.max_prefill_busy,
            "decode KV cache": self.decode_kv / targets.max_decode_kv,
            "link": self.link_busy / targets.max_link_busy,
        }
        if targets.max_prefill_queue_s:
            shares["prefill"] = max(shares["prefill"], self.prefill_queue_s / targets.max_prefill_queue_s)
        return max(shares, key=shares.__getitem__)


@dataclass(frozen=True)
class Option:
    """
    A layout :func:`rank_layouts` found, on *prefill_hosts* and *decode_hosts* hosts, and the most
    times faster than recorded it replays the trace within the targets (its *capacity*), with its
    *forecast* at that speed and what *limits* it there (:meth:`Forecast.limit`). From
    :func:`rank_session_layouts`, its capacity is the most sessions at once instead.
    """

    layout: Layout
    prefill_hosts: int
    decode_hosts: int
    capacity: float
    forecast: Forecast
    limits: str

    @property
    def capacity_per_gpu(self) -> float:
        return self.capacity / self.layout.gpus


@dataclass(frozen=True)
class Calibration:
    """Speeds measured on a run, and how its forecast compares with what the run's workers counted."""

    speeds: Speeds
    computed_tokens: int
    measured_computed_tokens: float
    queue_mean_s: float
    measured_queue_mean_s: float
    #: Decode's fullest KV cache, forecast before :attr:`Speeds.decode_kv_factor` and measured, as shares
    decode_kv_peak: float
    measured_decode_kv_peak: float | None
    #: Whether the prefill speed matches the run's queue, not only its compute time
    from_queue: bool


def kv_pool_tokens(
    footprint: ModelFootprint,
    *,
    gpu_bytes: int,
    tensor_parallel: int,
    memory_utilization: float = 0.9,
    kv_cache_dtype: str | None = None,
    overhead_bytes: int | None = None,
) -> int:
    """
    The tokens a worker's KV cache pool holds at *tensor_parallel*, from the room
    :func:`~production_test_framework.vllm.model_fit.kv_room_bytes` leaves, with
    :func:`~production_test_framework.vllm.model_fit.gpu_overhead_bytes` by default; 0 when none fit.
    """
    room = kv_room_bytes(
        footprint,
        gpu_bytes=gpu_bytes,
        tensor_parallel=tensor_parallel,
        memory_utilization=memory_utilization,
        overhead_bytes=gpu_overhead_bytes() if overhead_bytes is None else overhead_bytes,
    )
    return max(0, int(room // footprint.kv_bytes_per_token(tensor_parallel, kv_cache_dtype)))


def assumed_speeds(
    *, parameters: float, weight_bytes: float, gpu_flops: float, gpu_bytes_per_s: float, efficiency: float = 0.4
) -> Speeds:
    """
    Speeds before any run, from the model's *parameters* and *weight_bytes* and a GPU's dense
    *gpu_flops* and memory bandwidth: prefill takes 2 FLOPs a parameter a token, decode reads the
    weights once a token, each at *efficiency* of the GPU's peak. A rough start: calibrate on a run.
    """
    return Speeds(
        prefill_tokens_per_s={1: efficiency * gpu_flops / (2 * parameters)},
        inter_token_s={1: weight_bytes / (efficiency * gpu_bytes_per_s)},
        measured=False,
    )


def forecast_prefill(
    replay: Replay,
    *,
    workers: int,
    tokens_per_s: float,
    cache_tokens: float,
    slow_down: float = 1.0,
    pushes: _Pushes | None = None,
) -> PrefillForecast:
    """
    Replay the requests on *workers* prefill workers behind a round robin router, each computing
    *tokens_per_s*, first in first out, and holding *cache_tokens* of prefix cache, at *slow_down*
    times the trace's timing. With *pushes*, a request leaves prefill when its KV cache reaches
    decode, and holds its prompt's KV cache until then: a worker whose pool of *cache_tokens* that
    leaves no room for the next prompt waits for pushes to end before computing it, and computes
    slower while its own pushes fly.
    """
    free = [0.0] * workers
    busy = [0.0] * workers
    held: list[list[tuple[float, int]]] = [[] for _ in range(workers)]
    holding = [0] * workers
    queue: list[float] = []
    done: list[float] = []
    computed = replay.computed(workers, cache_tokens)
    for index, (arrival, tokens, prompt) in enumerate(
        zip(replay.arrival_s, computed, replay.prompt_tokens, strict=True)
    ):
        worker = index % workers
        arrival *= slow_down
        start = max(arrival, free[worker])
        computing = tokens / tokens_per_s
        if pushes:
            start, freed = _after_pushes(held[worker], start, holding[worker] + prompt - cache_tokens)
            holding[worker] -= freed
            # Every push left in the heap ends after start
            computing *= pushes.slowdown(len(held[worker]))
        free[worker] = start + computing
        busy[worker] += computing
        queue.append(start - arrival)
        if pushes:
            # No later push starts before its request arrives, nor before a prefill worker is free
            done.append(pushes.end(index, free[worker], max(arrival, min(free))))
            heapq.heappush(held[worker], (done[-1], prompt))
            holding[worker] += prompt
        else:
            done.append(free[worker])
    load = _busy_share(max(busy, default=0.0), replay.span_s(slow_down), any(computed))
    return PrefillForecast(sum(replay.prompt_tokens), sum(computed), queue, load, done)


def _after_pushes(held: list[tuple[float, int]], start: float, excess: int) -> tuple[float, int]:
    """
    When a prompt due at *start* can start on a prefill worker whose pushes in flight are *held*,
    ``(end, tokens)`` in a heap, and the prompt tokens they hold: the pushes leave in the order they
    end, those ended by then and as many more as free *excess* tokens of its pool. Pops them from
    *held*; returns the start and the tokens they freed.
    """
    freed = 0
    while held and (held[0][0] <= start or freed < excess):
        ended, tokens = heapq.heappop(held)
        start = max(start, ended)
        freed += tokens
    return start, freed


def _busy_share(busiest_s: float, span_s: float, computes: bool) -> float:
    """
    How busy the busiest worker is, *busiest_s* over *span_s*; with requests that all arrive at once,
    as busy as the time they take allows.
    """
    return busiest_s / span_s if span_s > 0 else (math.inf if computes else 0.0)


def forecast_decode(
    replay: Replay,
    prefill: PrefillForecast,
    *,
    workers: int,
    inter_token_s: float | Callable[[int], float],
    pool_tokens: int,
    kv_factor: float = 1.0,
    reserved_s: Sequence[float] | None = None,
    cache_tokens: float = 0,
) -> float:
    """
    The largest share of a decode worker's pool of *pool_tokens* the requests hold at once, times
    *kv_factor*: each leaves *prefill* for one of *workers* decode workers, round robin, and holds
    its prompt and output tokens until its last token, *inter_token_s* apart. Given as a function of
    the requests a worker holds, each step of one token for every request held takes the time at the
    requests writing then. With *reserved_s*, each request holds its prompt's tokens from then on:
    with KV caches pushed, decode takes room for one when the request arrives, before prefill. With
    *cache_tokens* of prefix cache, a prompt's tokens found there are shared, not held again.
    """
    # Cached: a curve is read once for each number of requests held
    step_s = functools.cache(inter_token_s if callable(inter_token_s) else lambda _held: inter_token_s)
    reserved = prefill.done_s if reserved_s is None else reserved_s
    prompts = replay.computed(workers, cache_tokens) if cache_tokens else replay.prompt_tokens
    requests = list(zip(reserved, prefill.done_s, prompts, replay.output_tokens, strict=True))
    peak = max(_decode_peak(requests[worker::workers], step_s) for worker in range(workers))
    return kv_factor * peak / pool_tokens if pool_tokens else math.inf


def _decode_peak(requests: Sequence[tuple[float, float, int, int]], step_s: Callable[[int], float]) -> int:
    """
    The most tokens one decode worker holds at once: *requests* as ``(reserved, start, prompt,
    output)``, each holding its prompt's tokens from *reserved*, then writing a token a step from
    *start*, a step taking *step_s* at the requests writing during it.
    """
    # Each request's reservation (0) comes before its start (1); all requests writing write at the
    # same pace: each ends when the tokens written by any one since the first start reach those at
    # its own start plus its output
    events = sorted(
        event
        for reserved, start, prompt, output in requests
        for event in ((reserved, 0, prompt, output), (max(start, reserved), 1, prompt, output))
    )
    ends: list[tuple[float, int]] = []
    written = now = 0.0
    held = peak = 0
    for at, starting, prompt, output in events:
        # Requests that end by then leave first
        while ends and (finish := now + (ends[0][0] - written) * step_s(len(ends))) <= at:
            now, written = finish, ends[0][0]
            while ends and ends[0][0] <= written:
                held -= heapq.heappop(ends)[1]
        if ends:
            written += (at - now) / step_s(len(ends))
        now = at
        if starting:
            heapq.heappush(ends, (written + output, prompt + output))
            held += output
        else:
            held += prompt
        peak = max(peak, held)
    return peak


def _decode_kv(
    replay: Replay,
    prefill: PrefillForecast,
    tp: int,
    workers: int,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    slow_down: float,
) -> float:
    """
    :func:`forecast_decode` for *workers* decode workers at tensor parallel *tp*, at
    :meth:`Speeds.decode_step_at`, each request taking room in decode when it arrives, at
    *slow_down* times the trace's timing, for the tokens not in the worker's prefix cache, its pool:
    the deployments push KV caches.
    """
    return forecast_decode(
        replay,
        prefill,
        workers=workers,
        inter_token_s=speeds.decode_step_at(tp),
        pool_tokens=pool_tokens[tp],
        kv_factor=speeds.kv_factor,
        reserved_s=[arrival * slow_down for arrival in replay.arrival_s],
        cache_tokens=pool_tokens[tp],
    )


def _busiest_link_s(layout: Layout, prefill_hosts: int, decode_hosts: int, transfer_s: Sequence[float]) -> float:
    """
    The seconds the busiest host's link spends sending or receiving the requests' KV caches, each
    taking *transfer_s*: a role's workers take its hosts in turn, and requests its workers in turn.
    """
    sending = [0.0] * prefill_hosts
    receiving = [0.0] * decode_hosts
    for index, seconds in enumerate(transfer_s):
        sending[index % layout.prefill_workers % prefill_hosts] += seconds
        receiving[index % layout.decode_workers % decode_hosts] += seconds
    return max(*sending, *receiving)


def _log_bisect(low: float, high: float, holds: Callable[[float], bool], tolerance: float) -> float:
    """Where *holds*, false at *low* and true at *high*, turns true, to *tolerance*, from above."""
    while high / low > 1 + tolerance:
        middle = math.sqrt(low * high)
        low, high = (low, middle) if holds(middle) else (middle, high)
    return high


def _meets_prefill(forecast: PrefillForecast, targets: Targets) -> bool:
    return forecast.busy <= targets.max_prefill_busy and (
        targets.max_prefill_queue_s is None or forecast.queue_mean_s <= targets.max_prefill_queue_s
    )


def _longest(replay: Replay) -> int:
    """The most tokens a request of *replay* holds: its prompt and its answer."""
    return max(map(sum, zip(replay.prompt_tokens, replay.output_tokens, strict=True)), default=0)


def _sizes(cluster: Cluster, pool_tokens: Mapping[int, int], longest: int) -> list[int]:
    """The tensor parallel sizes a worker fits on one host at, with room for *longest* tokens."""
    return sorted(tp for tp, tokens in pool_tokens.items() if tp <= cluster.gpus_per_host and tokens >= longest)


def _places(cluster: Cluster, *workers: tuple[int, int]) -> bool:
    """Whether *workers*, as ``(tensor parallel size, count)``, fit on the hosts, each on one: largest first."""
    free = [cluster.gpus_per_host] * cluster.hosts
    for tp in sorted((tp for tp, count in workers for _ in range(count)), reverse=True):
        host = next((i for i, gpus in enumerate(free) if gpus >= tp), None)
        if host is None:
            return False
        free[host] -= tp
    return True


def _fewest_prefill_workers(
    replay: Replay, tokens_per_s: float, cache_tokens: float, targets: Targets, slow_down: float
) -> int:
    """
    The fewest workers that can keep under the busy target: the busiest does at least its share of
    the tokens one worker computes, as more workers split the prefix cache's hits.
    """
    span = replay.span_s(slow_down)
    if span <= 0:
        return 1
    tokens = sum(replay.computed(1, cache_tokens))
    return max(1, math.ceil(tokens / (tokens_per_s * span * targets.max_prefill_busy)))


def _layout_at(
    replay: Replay,
    cluster: Cluster,
    pool_tokens: Mapping[int, int],
    sizes: Sequence[int],
    speeds: Speeds,
    targets: Targets,
    slow_down: float,
) -> Advice | None:
    """The layout with the fewest GPUs that meets *targets* at *slow_down*, the least queued first; None if none."""
    prefills: list[tuple[Layout, PrefillForecast]] = []
    for tp in sizes:
        rate = speeds.prefill_at(tp)
        # More workers only shorten the queue: the fewest that meet the targets, with room for a decode worker
        for workers in itertools.count(_fewest_prefill_workers(replay, rate, pool_tokens[tp], targets, slow_down)):
            if not _places(cluster, (tp, workers), (sizes[0], 1)):
                break
            forecast = forecast_prefill(
                replay, workers=workers, tokens_per_s=rate, cache_tokens=pool_tokens[tp], slow_down=slow_down
            )
            if _meets_prefill(forecast, targets):
                prefills.append((Layout(tp, workers, 0, 0), forecast))
                break
    best: Advice | None = None
    best_gpus = math.inf
    for prefill_layout, prefill in sorted(prefills, key=lambda p: (p[0].gpus, p[1].queue_mean_s)):
        for tp in sizes:
            for workers in itertools.count(1):
                layout = replace(prefill_layout, decode_tp=tp, decode_workers=workers)
                if layout.gpus >= best_gpus or not _places(
                    cluster, (layout.prefill_tp, layout.prefill_workers), (tp, workers)
                ):
                    break
                kv = _decode_kv(replay, prefill, tp, workers, pool_tokens, speeds, slow_down)
                if kv <= targets.max_decode_kv:
                    best, best_gpus = Advice(layout, prefill, kv, slow_down), layout.gpus
                    break
    return best


def _notes(advice: Advice, speeds: Speeds) -> tuple[str, ...]:
    notes = []
    if not speeds.measured:
        notes.append("Speeds and decode's KV cache factor assumed, not measured: calibrate them on a run.")
    elif advice.layout:
        guessed = [
            f"{role} TP {tp}"
            for role, tp, measured in (
                ("prefill", advice.layout.prefill_tp, speeds.prefill_tokens_per_s),
                ("decode", advice.layout.decode_tp, speeds.inter_token_s),
            )
            if tp not in measured
        ]
        if guessed:
            notes.append(f"Speeds not measured at {' and '.join(guessed)}: extrapolated from other sizes.")
    if advice.slow_down > 1:
        notes.append(f"The cluster keeps up only with the trace replayed {advice.slow_down:.2f} times slower.")
    return tuple(notes)


def advise(
    replay: Replay,
    *,
    cluster: Cluster,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    targets: Targets | None = None,
) -> Advice:
    """
    The layout of prefill and decode workers with the fewest GPUs of *cluster* that replays
    *replay* within *targets*, by default :class:`Targets`'s, a worker's KV cache pool holding
    *pool_tokens* at each tensor parallel size it may have. A prefill worker's prefix cache is its
    pool. When no layout keeps up with the trace's timing, the least slow-down, to 1%, at which one
    does.
    """
    sizes = _sizes(cluster, pool_tokens, _longest(replay))
    targets = targets or Targets()

    def at(slow_down: float) -> Advice | None:
        return _layout_at(replay, cluster, pool_tokens, sizes, speeds, targets, slow_down) if sizes else None

    advice = at(1.0)
    if advice is None and at(MAX_SLOW_DOWN):
        advice = at(_log_bisect(1.0, MAX_SLOW_DOWN, lambda slow_down: at(slow_down) is not None, 0.01))
    if advice is None:
        return Advice(None, notes=(f"No layout keeps up even with the trace {MAX_SLOW_DOWN:g} times slower.",))
    return replace(advice, notes=_notes(advice, speeds))


def _host_layouts(cluster: Cluster, sizes: Sequence[int]) -> Iterable[tuple[Layout, int, int]]:
    """
    Each layout that gives whole hosts to prefill and to decode, each filled with workers of one
    size, as ``(layout, prefill hosts, decode hosts)``; on a single host, each split of its GPUs.
    """
    gpus = cluster.gpus_per_host
    if cluster.hosts == 1:
        for prefill_tp, decode_tp in itertools.product(sizes, sizes):
            for prefill in range(1, (gpus - decode_tp) // prefill_tp + 1):
                for decode in range(1, (gpus - prefill * prefill_tp) // decode_tp + 1):
                    yield Layout(prefill_tp, prefill, decode_tp, decode), 1, 1
        return
    for prefill_hosts in range(1, cluster.hosts):
        for decode_hosts in range(1, cluster.hosts - prefill_hosts + 1):
            for prefill_tp, decode_tp in itertools.product(sizes, sizes):
                layout = Layout(
                    prefill_tp, prefill_hosts * (gpus // prefill_tp), decode_tp, decode_hosts * (gpus // decode_tp)
                )
                yield layout, prefill_hosts, decode_hosts


def _forecast_within(
    replay: Replay,
    layout: Layout,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    targets: Targets,
    slow_down: float,
    *,
    network: Network | None,
    link_s: float,
) -> Forecast | None:
    """
    *layout*'s forecast where it replays *replay* within *targets* at *slow_down*, else None, as
    soon as a target is missed: with *network*, each request's KV cache pushed to decode, which
    starts it later and holds prefill's room meanwhile, and *link_s*, the seconds the busiest host's
    link spends on them.
    """
    span_s = replay.span_s(slow_down)
    if link_s > targets.max_link_busy * span_s:
        return None
    prefill = _layout_prefill(replay, layout, pool_tokens, speeds, slow_down, network)
    if not _meets_prefill(prefill, targets):
        return None
    kv = _decode_kv(replay, prefill, layout.decode_tp, layout.decode_workers, pool_tokens, speeds, slow_down)
    if kv > targets.max_decode_kv:
        return None
    return Forecast(prefill.busy, prefill.queue_mean_s, kv, link_s / span_s if span_s else 0.0)


def _layout_prefill(
    replay: Replay,
    layout: Layout,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    slow_down: float,
    network: Network | None,
) -> PrefillForecast:
    """*layout*'s prefill forecast at *slow_down*, each request's KV cache pushed to decode over *network* if any."""
    pushes = network and _Pushes(
        layout.decode_workers,
        replay.computed(layout.decode_workers, pool_tokens[layout.decode_tp]),
        network.push_s_per_byte(layout.prefill_tp, layout.decode_tp),
        network.kv_bytes_per_token,
        speeds.push_slowdown_at(layout.prefill_tp),
    )
    return forecast_prefill(
        replay,
        workers=layout.prefill_workers,
        tokens_per_s=speeds.prefill_at(layout.prefill_tp),
        cache_tokens=pool_tokens[layout.prefill_tp],
        slow_down=slow_down,
        pushes=pushes,
    )


def rate_requests(
    rate: float, count: int, prompt_tokens: int, output_tokens: int, *, poisson: bool = False, seed: int = 0
) -> list[dict[str, Any]]:
    """
    *count* requests sent at *rate* a second, each of *prompt_tokens* and *output_tokens*, in the
    form :class:`Replay` reads: evenly spaced, or at the random intervals of a Poisson process when
    *poisson*, drawn from *seed*. They share no prefix, as random text does not. Ranked by
    :func:`rank_layouts`, an option's capacity times *rate* is the highest rate it keeps up with.
    """
    draw = random.Random(seed)
    arrival_ms = 0.0
    requests = []
    for _ in range(count):
        requests.append({"timestamp": arrival_ms, "input_length": prompt_tokens, "output_length": output_tokens})
        arrival_ms += 1000 * (draw.expovariate(rate) if poisson else 1 / rate)
    return requests


@dataclass(frozen=True)
class SessionCall:
    """
    A model call of an agent's session: its prompt, the tokens that start it as they started the
    previous call's prompt, its answer, and how long the session pauses after the previous call's
    answer before sending it.
    """

    prompt_tokens: int
    prefix_tokens: int
    output_tokens: int
    pause_s: float = 0.0


#: The timing events a call's prompt waits for and those of its answer, as inference-perf's
#: ``tracelab_trace_replay`` reads them; a usage report, written after the tools ran, is neither
INPUT_EVENTS = frozenset({"user_message", "tool_result"})
OUTPUT_EVENTS = frozenset({"reasoning", "text", "tool_call"})


def _call_bounds(row: Mapping[str, Any]) -> tuple[datetime | None, datetime | None]:
    """
    When the call of *row* was sent, at its last input event, and answered, at its last output
    event, as inference-perf times it; the other bound in place of a missing one.
    """
    timed = [
        (event.get("event_type"), datetime.fromisoformat(event["timestamp"]))
        for event in row.get("timing_events") or ()
        if event.get("timestamp")
    ]
    inputs = [stamp for kind, stamp in timed if kind in INPUT_EVENTS]
    outputs = [stamp for kind, stamp in timed if kind in OUTPUT_EVENTS]
    if not inputs and not outputs:
        return None, None
    return (max(inputs) if inputs else min(outputs)), (max(outputs) if outputs else max(inputs))


def session_calls(
    sessions: Iterable[Iterable[Mapping[str, Any]]], max_pause_s: float | None = None
) -> list[list[SessionCall]]:
    """
    The calls of *sessions*, each its rows in the format inference-perf's ``tracelab_trace_replay``
    reads, in ``round_index`` order (as :func:`~production_test_framework.workload.session_trace.pick_sessions`
    gives them). A call's pause runs from the previous call's answer to its own sending
    (:func:`_call_bounds`), as the replay waits after an answer, at most *max_pause_s* when given.
    """
    calls_of = []
    for rows in sessions:
        calls: list[SessionCall] = []
        answered = None
        for row in rows:
            sent, end = _call_bounds(row)
            pause = max(0.0, (sent - answered).total_seconds()) if sent and answered else 0.0
            calls.append(
                SessionCall(
                    int(row.get("input_tokens_total") or 0),
                    int(row.get("prefix_tokens") or 0),
                    int(row.get("output_tokens") or 0),
                    pause if max_pause_s is None else min(pause, max_pause_s),
                )
            )
            answered = end
        calls_of.append(calls)
    return calls_of


def session_requests(
    sessions: Sequence[Sequence[SessionCall]],
    concurrent: int,
    answer_s: Callable[[dict[str, Any]], float] | None = None,
) -> list[dict[str, Any]]:
    """
    The requests of *sessions* replayed *concurrent* at a time, in the form :class:`Replay` reads,
    in the order they are sent: a session starts when one before it ends, and sends each call when
    the previous one is answered and its pause is over. *answer_s* is called with each request as it
    is sent, in that order, and gives the seconds to its last token (by default 0). Each request
    names its place in its session as ``call``; its ``hash_ids`` keep the blocks its prefix shares
    with the previous call's prompt and add new ones.
    """
    answer_s = answer_s or (lambda _request: 0.0)
    waiting = iter([calls for calls in sessions if calls])
    sends: list[tuple[float, int, Sequence[SessionCall], int, list[int]]] = []
    order = itertools.count()
    block_ids = itertools.count()

    def start(at: float) -> None:
        if (calls := next(waiting, None)) is not None:
            heapq.heappush(sends, (at, next(order), calls, 0, []))

    for _ in range(max(1, concurrent)):
        start(0.0)
    requests = []
    while sends:
        sent, _, calls, call, blocks = heapq.heappop(sends)
        request = calls[call]
        kept = blocks[: request.prefix_tokens // BLOCK_TOKENS]
        blocks = kept + [next(block_ids) for _ in range(-(-request.prompt_tokens // BLOCK_TOKENS) - len(kept))]
        requests.append(
            {
                "timestamp": 1000 * sent,
                "input_length": request.prompt_tokens,
                "output_length": request.output_tokens,
                "hash_ids": blocks,
                "call": call,
            }
        )
        answered = sent + answer_s(requests[-1])
        if call + 1 < len(calls):
            heapq.heappush(sends, (answered + calls[call + 1].pause_s, next(order), calls, call + 1, blocks))
        else:
            start(answered)
    return requests


def _session_replay(
    sessions: Sequence[Sequence[SessionCall]],
    concurrent: int,
    layout: Layout,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
) -> Replay:
    """
    *sessions* replayed *concurrent* at a time on *layout*: each call answered when its prompt is
    computed, first in first out on prefill workers behind a round robin router, less what their
    prefix caches hold, then its answer written on decode workers, round robin too, at the time a
    token for the requests the worker then holds (:meth:`Speeds.decode_step_at`). The KV cache
    pushes are left out of the answers' time; the forecast checked on the replay counts them. Only
    the calls sent until the last session starts are kept: until then every slot holds a session,
    so the load is steady, where the longest sessions would leave it ever lighter after.
    """
    sent: collections.deque[dict[str, Any]] = collections.deque()
    hits = prefill_hits(
        iter(sent.popleft, None),
        prefill_workers=layout.prefill_workers,
        gpu_cache_tokens=pool_tokens[layout.prefill_tp],
    )
    free = [0.0] * layout.prefill_workers
    # When each request a decode worker holds writes its last token
    writing: list[list[float]] = [[] for _ in range(layout.decode_workers)]
    turn, decode_turn = itertools.count(), itertools.count()
    tokens_per_s = speeds.prefill_at(layout.prefill_tp)
    step_s = speeds.decode_step_at(layout.decode_tp)

    def answer_s(request: dict[str, Any]) -> float:
        sent.append(request)
        _, _, cached = next(hits)
        worker = next(turn) % layout.prefill_workers
        arrival = request["timestamp"] / 1000
        free[worker] = max(arrival, free[worker]) + (request["input_length"] - cached) / tokens_per_s
        held = writing[next(decode_turn) % layout.decode_workers]
        while held and held[0] <= free[worker]:
            heapq.heappop(held)
        done = free[worker] + request["output_length"] * step_s(len(held) + 1)
        heapq.heappush(held, done)
        return done - arrival

    requests = session_requests(sessions, concurrent, answer_s)
    steady_ms = max(request["timestamp"] for request in requests if not request["call"])
    return Replay(request for request in requests if request["timestamp"] <= steady_ms)


def _session_option(
    sessions: Sequence[Sequence[SessionCall]],
    layout: Layout,
    prefill_hosts: int,
    decode_hosts: int,
    most: int,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    targets: Targets,
    network: Network | None,
) -> Option | None:
    """
    *layout*'s :func:`rank_session_layouts` option: the most sessions at once, up to *most*, it
    keeps up with, and with every fewer; None if not even one. Counts are tried from one up, not
    bisected: decode's peak KV cache depends on which long sessions overlap, so one more session
    can lower it, and a count that holds says nothing of those below it. This costs a replay for
    each count up to the capacity, where a bisect would cost one for each halving.
    """
    capacity, forecast = 0, None
    for concurrent in range(1, most + 1):
        replay = _session_replay(sessions, concurrent, layout, pool_tokens, speeds)
        transfer_s = network.transfer_s(replay) if network else None
        link_s = _busiest_link_s(layout, prefill_hosts, decode_hosts, transfer_s) if transfer_s else 0.0
        found = _forecast_within(replay, layout, pool_tokens, speeds, targets, 1.0, network=network, link_s=link_s)
        if found is None:
            break
        capacity, forecast = concurrent, found
    if forecast is None:
        return None
    return Option(layout, prefill_hosts, decode_hosts, capacity, forecast, forecast.limit(targets))


def rank_session_layouts(
    sessions: Sequence[Sequence[SessionCall]],
    *,
    cluster: Cluster,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    targets: Targets | None = None,
    limit: int = 5,
    network: Network | None = None,
    max_model_len: int = 0,
) -> list[Option]:
    """
    As :func:`rank_layouts`, for agents' *sessions*, on workers whose pool holds *max_model_len*
    tokens, the context they are served with, as vLLM asks: each option's capacity is the most
    sessions at once, up to :data:`MAX_SESSIONS` and the sessions given over
    :data:`SESSIONS_PER_SLOT`, that it replays within *targets*, as every fewer count does, each call
    sent when the previous one is answered and its pause is over. Prefill's queue, the pushes and
    decode's time a token slow the answers, and so the calls that follow. A layout that does not
    keep up with one session at a time is left out.
    """
    targets = targets or Targets()
    network = network if cluster.hosts > 1 else None
    longest = max((call.prompt_tokens + call.output_tokens for calls in sessions for call in calls), default=0)
    most = min(MAX_SESSIONS, len(sessions) // SESSIONS_PER_SLOT)

    def option_of(layout: Layout, prefill_hosts: int, decode_hosts: int) -> Option | None:
        return _session_option(
            sessions, layout, prefill_hosts, decode_hosts, most, pool_tokens, speeds, targets, network
        )

    return _ranked(cluster, pool_tokens, max(longest, max_model_len), limit, option_of)


def _ranked(
    cluster: Cluster,
    pool_tokens: Mapping[int, int],
    longest: int,
    limit: int,
    option_of: Callable[[Layout, int, int], Option | None],
) -> list[Option]:
    """
    Up to *limit* of the options *option_of* finds for *cluster*'s layouts, ``(layout, prefill
    hosts, decode hosts)``, on workers with room for *longest* tokens: best first, by capacity for
    each GPU, then by fewer GPUs.
    """
    options = [
        option
        for layout, prefill_hosts, decode_hosts in _host_layouts(cluster, _sizes(cluster, pool_tokens, longest))
        if (option := option_of(layout, prefill_hosts, decode_hosts))
    ]
    options.sort(key=lambda option: (-option.capacity_per_gpu, option.layout.gpus))
    return options[:limit]


def rank_layouts(
    replay: Replay,
    *,
    cluster: Cluster,
    pool_tokens: Mapping[int, int],
    speeds: Speeds,
    targets: Targets | None = None,
    limit: int = 5,
    network: Network | None = None,
) -> list[Option]:
    """
    Up to *limit* layouts that give each of *cluster*'s hosts to prefill or to decode (or split a
    single host's GPUs), best first: by capacity, the most times faster than recorded each replays
    *replay* within *targets*, to 1%, for each GPU, then by fewer GPUs. Pools and speeds as for
    :func:`advise`. With *network*, on several hosts, each request's KV cache takes its time to
    reach decode (:meth:`Network.push_s_per_byte`), and the links must stay within the target too.
    Each option carries its forecast at its capacity. A layout that does not keep up even
    :data:`MAX_SLOW_DOWN` times slower is left out.
    """
    targets = targets or Targets()
    network = network if cluster.hosts > 1 else None
    transfer_s = network.transfer_s(replay) if network else None

    def option_of(layout: Layout, prefill_hosts: int, decode_hosts: int) -> Option | None:
        link_s = _busiest_link_s(layout, prefill_hosts, decode_hosts, transfer_s) if transfer_s else 0.0
        # The forecast at each slow-down it keeps up at
        held: dict[float, Forecast] = {}

        def holds(slow_down: float) -> bool:
            found = _forecast_within(
                replay, layout, pool_tokens, speeds, targets, slow_down, network=network, link_s=link_s
            )
            if found:
                held[slow_down] = found
            return found is not None

        if not holds(MAX_SLOW_DOWN):
            return None
        slow_down = (
            1 / MAX_SLOW_DOWN
            if holds(1 / MAX_SLOW_DOWN)
            else _log_bisect(1 / MAX_SLOW_DOWN, MAX_SLOW_DOWN, holds, 0.01)
        )
        # The search ends on a slow-down it held at
        forecast = held[slow_down]
        return Option(layout, prefill_hosts, decode_hosts, 1 / slow_down, forecast, forecast.limit(targets))

    return _ranked(cluster, pool_tokens, _longest(replay), limit, option_of)


def calibrate(
    replay: Replay,
    prefill: Sequence[WorkerKvStats],
    decode: Sequence[WorkerKvStats],
    *,
    prefill_tp: int,
    decode_tp: int,
    slow_down: float = 1.0,
) -> Calibration:
    """
    The speeds, at *prefill_tp* and *decode_tp*, that make the forecast of a run of *replay* match
    what its *prefill* and *decode* workers measured. Prefill's is the slowest at which the forecast
    queues no longer than the run, from prompt tokens computed over the time computing them up: that
    one leaves out batching. It is that one when the run queued longer even so: what queued it was
    not the arrivals. Decode's KV cache factor is measured only when prefill kept up and decode's
    cache did not fill: an overloaded prefill sends requests on in bigger bunches than a layout that
    meets :class:`Targets` does. Decode's speed is kept even then: a worker holding more requests
    is slower, so it errs slow. Raises ValueError without the workers' timings or their caches' sizes.
    """
    timed = sum(w.timed_requests for w in prefill)
    computing = sum(w.prefill_seconds for w in prefill)
    decoded = sum(w.decoded_tokens for w in decode)
    caches = [w.cache_tokens for w in prefill if w.cache_tokens is not None]
    pools = [w.pool_tokens for w in decode if w.pool_tokens]
    measured_computed = sum(w.computed_tokens for w in prefill)
    if not (replay.requests and timed and computing and measured_computed and decoded and caches and pools):
        raise ValueError("calibrate needs the run's requests and its prefill and decode workers' timings and caches")
    measured_queue = sum(w.queue_seconds for w in prefill) / timed
    rate, forecast, from_queue = _fitted_prefill(
        replay, len(prefill), min(caches), measured_computed / computing, measured_queue, slow_down
    )
    inter_token_s = sum(w.inter_token_seconds for w in decode) / decoded
    kv, measured_kv, kv_factor = _decode_kv_factor(replay, forecast, decode, inter_token_s, min(pools), slow_down)
    return Calibration(
        speeds=Speeds(
            {prefill_tp: rate},
            {decode_tp: inter_token_s},
            kv_factor,
            pushes_counted=frozenset({prefill_tp}),
            decode_counted=frozenset({decode_tp}),
        ),
        computed_tokens=forecast.computed_tokens,
        measured_computed_tokens=measured_computed,
        queue_mean_s=forecast.queue_mean_s,
        measured_queue_mean_s=measured_queue,
        decode_kv_peak=kv,
        measured_decode_kv_peak=measured_kv,
        from_queue=from_queue,
    )


def _fitted_prefill(
    replay: Replay, workers: int, cache_tokens: float, rate: float, measured_queue_s: float, slow_down: float
) -> tuple[float, PrefillForecast, bool]:
    """
    Prefill's speed and its forecast of *replay*: *rate*, the tokens computed over the time computing them,
    unless its forecast queues longer than the run's *measured_queue_s*. Then the slowest speed whose forecast
    does not, and True.
    """

    def run(tokens_per_s: float) -> PrefillForecast:
        return forecast_prefill(
            replay, workers=workers, tokens_per_s=tokens_per_s, cache_tokens=cache_tokens, slow_down=slow_down
        )

    forecast = run(rate)
    if forecast.queue_mean_s <= measured_queue_s:
        return rate, forecast, False
    # The queue shortens as the rate grows
    rate = _log_bisect(rate, rate * 100, lambda r: run(r).queue_mean_s <= measured_queue_s, 1e-7)
    return rate, run(rate), True


def _decode_kv_factor(
    replay: Replay,
    forecast: PrefillForecast,
    decode: Sequence[WorkerKvStats],
    inter_token_s: float,
    pool_tokens: int,
    slow_down: float,
) -> tuple[float, float | None, float | None]:
    """
    Decode's forecast KV cache peak for :func:`calibrate`, its *decode* workers' measured one, and
    the second over the first where they compare: prefill kept up and decode's cache did not fill.
    """
    kv = forecast_decode(
        replay,
        forecast,
        workers=len(decode),
        inter_token_s=inter_token_s,
        pool_tokens=pool_tokens,
        reserved_s=[arrival * slow_down for arrival in replay.arrival_s],
        cache_tokens=pool_tokens,
    )
    measured_kv, full = _measured_decode_kv(decode)
    comparable = forecast.busy <= 1 and measured_kv is not None and not full
    return kv, measured_kv, measured_kv / kv if comparable and 0 < kv < math.inf else None


def _measured_decode_kv(decode: Sequence[WorkerKvStats]) -> tuple[float | None, bool]:
    """The *decode* workers' KV cache peak, a fraction of a pool, None unread; and whether a cache filled."""
    peaks = [w.usage_max_pct for w in decode if w.usage_max_pct is not None]
    measured = max(peaks) / 100 if peaks else None
    return measured, any(w.preemptions for w in decode) or (measured is not None and measured >= 1)
