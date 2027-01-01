# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report the power and energy, GPU activity and vLLM KV cache use a
:class:`~production_test_framework.agentx.power.PowerSampler` measured during a run.
"""

import statistics
from collections.abc import Callable, Iterable

from ..agentx.power import GpuReading, GpuSample, PowerSummary
from ..agentx.run_power import run_power
from .charts import Line, styled_timeline_figure, timeline_figure
from .formatting import format_cell

__all__ = [
    "gpu_activity_figure",
    "kv_cache_figure",
    "power_over_time_figure",
    "power_summary_rows",
    "report_power",
]

JOULES_PER_WH = 3600.0

#: Caption under the power over time figure: what the totals cover.
POWER_CAPTION = (
    "Power is the total of every GPU of the sampled machine, idle ones included, and the server's wall power "
    "where it could be read, drawn only at samples where all of them were read. Energy is that power over "
    "the sampling window, from the workload's start until it was seen to finish: what the run took to complete."
)

#: Caption under the GPU activity figure: what busy does and does not mean.
BUSY_CAPTION = (
    "Busy is the share of each sample period a GPU ran any kernel, as nvidia-smi (utilization.gpu) or "
    "amd-smi (gfx_activity) report it; it can read near 100% well short of the GPU's capacity, so read "
    "it with the power drawn. Memory busy is the share of the period its memory was read or written."
)

#: Caption under the KV cache figure when it has a transfer panel.
TRANSFER_RATE_CAPTION = (
    "Transfer rate is the KV cache each worker moved over NIXL in each sample period, from vLLM's metrics, "
    "which count it on decode when it pulls and on prefill when it pushes; workers that moved none are left out."
)

Lines = list[tuple[str, list[tuple[float, float]]]]
Values = Iterable[tuple[float, list[tuple[str, float | None]]]]

#: The thin (each GPU or worker) and bold (their mean) line style of each disaggregated role.
ROLE_STYLES = {"prefill": ("cp1", "cp4"), "decode": ("cd1", "cd4")}


def power_summary_rows(power: PowerSummary) -> list[list[str]]:
    """What a power sampler measured during the run, as (measure, value, unit) rows."""
    not_measured = "not measured"
    no_server = power.server_unavailable or not_measured
    total = run_power(power)
    return [
        ["samples", format_cell(power.samples), ""],
        ["GPUs sampled", format_cell(power.gpu_count), ""],
        ["GPU power limit", format_cell(power.gpu_limit_w), "W/GPU"],
        ["GPU power mean", format_cell(power.gpu_avg_w) if power.gpu_avg_w is not None else not_measured, "W/GPU"],
        ["GPU power max", format_cell(power.gpu_max_w) if power.gpu_max_w is not None else not_measured, "W/GPU"],
        ["GPU busy mean", _percent(power.gpu_busy_avg_pct, not_measured), "%"],
        ["GPU busy max", _percent(power.gpu_busy_max_pct, not_measured), "%"],
        ["GPU memory busy mean", _percent(power.gpu_memory_busy_avg_pct, not_measured), "%"],
        [
            "server wall power mean",
            format_cell(power.server_avg_w) if power.server_avg_w is not None else no_server,
            "W",
        ],
        [
            "server wall power max",
            format_cell(power.server_max_w) if power.server_max_w is not None else no_server,
            "W",
        ],
        ["sampling window", _number(total.seconds, not_measured), "s"],
        ["total GPU power mean", _number(total.gpu_avg_w, not_measured), "W"],
        ["total GPU energy of the run", _number(_wh(total.gpu_joules), not_measured), "Wh"],
        ["total server energy of the run", _number(_wh(total.server_joules), no_server), "Wh"],
    ]


def _wh(joules: float | None) -> float | None:
    return joules / JOULES_PER_WH if joules is not None else None


def _number(value: float | None, missing: str = "-") -> str:
    return f"{value:,.1f}" if value is not None else missing


def power_over_time_figure(power: PowerSummary) -> str:
    """The GPUs' total power and the server's wall power over the run, or "" with fewer than two samples."""
    total = run_power(power)
    lines = [("GPUs, total", total.gpu_watts, "cs4"), ("server wall power", total.server_watts, "cs1")]
    drawn: list[Line] = [line for line in lines if line[1]]
    return styled_timeline_figure([("Total power", "W", drawn, 0.0)], [(css, label) for label, _, css in drawn])


def _percent(value: float | None, missing: str) -> str:
    return f"{value:.1f}" if value is not None else missing


def _series(samples: Values, mean_label: str) -> Lines:
    """Each label's ``(seconds, value)`` points, then their mean's; [] when no sample has a value."""
    per_label: dict[str, list[tuple[float, float]]] = {}
    mean = []
    for seconds, values in samples:
        present = [(label, v) for label, v in values if v is not None]
        for label, v in present:
            per_label.setdefault(label, []).append((seconds, v))
        if present:
            mean.append((seconds, statistics.mean(v for _, v in present)))
    return [*per_label.items(), (mean_label, mean)] if mean else []


def _by_role(samples: Values, roles: dict[str, str]) -> list[Line]:
    """
    Each label's points in its role's thin style, then each role's mean in its bold style; labels
    with no prefill or decode role in *roles* are left out.
    """
    per_label: dict[str, list[tuple[float, float]]] = {}
    means: dict[str, list[tuple[float, float]]] = {}
    for seconds, values in samples:
        by_role: dict[str, list[float]] = {}
        for label, v in values:
            if v is None or roles.get(label) not in ROLE_STYLES:
                continue
            per_label.setdefault(label, []).append((seconds, v))
            by_role.setdefault(roles[label], []).append(v)
        for role, present in by_role.items():
            means.setdefault(role, []).append((seconds, statistics.mean(present)))
    return [
        *((f"{label} ({roles[label]})", points, ROLE_STYLES[roles[label]][0]) for label, points in per_label.items()),
        *((f"{role} mean", means[role], ROLE_STYLES[role][1]) for role in ROLE_STYLES if role in means),
    ]


def _role_legend(noun: str) -> list[tuple[str, str]]:
    return [
        entry
        for role, (thin, bold) in ROLE_STYLES.items()
        for entry in ((thin, f"each {role} {noun}"), (bold, f"{role} mean"))
    ]


def _disaggregated(roles: dict) -> bool:
    return set(ROLE_STYLES) <= set(roles.values())


def _gpu_values(timeline: list[GpuSample], value: Callable[[GpuReading], float | None]) -> Values:
    return ((s.seconds, [(f"GPU {gpu.index}", value(gpu)) for gpu in s.gpus]) for s in timeline)


def _lines(timeline: list[GpuSample], value: Callable[[GpuReading], float | None]) -> Lines:
    """Each GPU's ``(seconds, value)`` points, then their mean's; [] when no sample has a value."""
    return _series(_gpu_values(timeline, value), "mean of the GPUs")


def _usage_values(timeline: list[GpuSample]) -> Values:
    return ((s.seconds, [(w.endpoint, w.kv_cache_usage_pct) for w in s.workers]) for s in timeline)


def _usage_lines(timeline: list[GpuSample]) -> Lines:
    return _series(_usage_values(timeline), "mean of the workers")


def _transfer_rates(timeline: list[GpuSample]) -> list[tuple[float, list[tuple[str, float | None]]]]:
    """GB/s each worker moved between samples; workers that never moved any are left out."""
    last: dict[str, tuple[float, float]] = {}
    rates: list[tuple[float, list[tuple[str, float | None]]]] = []
    moved: set[str] = set()
    for sample in timeline:
        values: list[tuple[str, float | None]] = []
        for worker in sample.workers:
            if worker.kv_bytes_transferred is None:
                continue
            before = last.get(worker.endpoint)
            last[worker.endpoint] = (sample.seconds, worker.kv_bytes_transferred)
            # A drop in the running total means the worker restarted: start again from it.
            if before is None or sample.seconds <= before[0] or worker.kv_bytes_transferred < before[1]:
                continue
            delta = worker.kv_bytes_transferred - before[1]
            if delta:
                moved.add(worker.endpoint)
            values.append((worker.endpoint, delta / (sample.seconds - before[0]) / 1e9))
        rates.append((sample.seconds, values))
    return [(seconds, [(name, v) for name, v in values if name in moved]) for seconds, values in rates] if moved else []


def _transfer_rate_lines(timeline: list[GpuSample]) -> Lines:
    return _series(_transfer_rates(timeline), "mean of the workers")


def _gpu_value(name: str) -> Callable[[GpuReading], float | None]:
    def value(gpu: GpuReading) -> float | None:
        return getattr(gpu, name)

    return value


GPU_PANELS = (("GPU busy", "%", "busy_pct"), ("GPU memory busy", "%", "memory_busy_pct"), ("GPU power", "W", "power_w"))


def gpu_activity_figure(power: PowerSummary) -> str:
    """
    Busy, memory busy and power of each GPU over the run, or "" with fewer than two samples. In a
    disaggregated run each GPU is drawn in its worker's role, with a mean for prefill and for decode.
    """
    tops = {"busy_pct": 100.0, "memory_busy_pct": 100.0, "power_w": power.gpu_limit_w or 0.0}
    if _disaggregated(power.gpu_roles):
        roles = {f"GPU {gpu}": role for gpu, role in power.gpu_roles.items()}
        return styled_timeline_figure(
            [
                (title, unit, _by_role(_gpu_values(power.timeline, _gpu_value(name)), roles), tops[name])
                for title, unit, name in GPU_PANELS
            ],
            _role_legend("GPU"),
        )
    return timeline_figure(
        [(title, unit, _lines(power.timeline, _gpu_value(name)), tops[name]) for title, unit, name in GPU_PANELS]
    )


def kv_cache_figure(power: PowerSummary) -> str:
    """
    Each vLLM worker's KV cache usage and NIXL transfer rate over the run, or "" without two samples;
    split by role, as :func:`gpu_activity_figure` is, in a disaggregated run.
    """
    if _disaggregated(power.worker_roles):
        return styled_timeline_figure(
            [
                ("KV cache usage", "%", _by_role(_usage_values(power.timeline), power.worker_roles), 100.0),
                ("KV transfer rate", "GB/s", _by_role(_transfer_rates(power.timeline), power.worker_roles), 0.0),
            ],
            _role_legend("worker"),
        )
    return timeline_figure(
        [
            ("KV cache usage", "%", _usage_lines(power.timeline), 100.0),
            ("KV transfer rate", "GB/s", _transfer_rate_lines(power.timeline), 0.0),
        ],
        legend=("each vLLM worker", "mean of the workers"),
    )


def report_power(reporter, power: PowerSummary | None) -> None:
    """
    The "Measured power" table, the power over time, the GPU activity and vLLM KV
    cache use over the run, and why any reading was unavailable; nothing without *power*.
    """
    if power is None:
        return
    reporter.table(["measure", "value", "unit"], power_summary_rows(power), title="Measured power", left={2})
    if figure := power_over_time_figure(power):
        reporter.figure(figure, title="Power over time")
        reporter.note(POWER_CAPTION)
    if figure := gpu_activity_figure(power):
        reporter.figure(figure, title="GPU activity")
        reporter.note(BUSY_CAPTION)
    if figure := kv_cache_figure(power):
        reporter.figure(figure, title="vLLM KV cache")
        if _transfer_rates(power.timeline):
            reporter.note(TRANSFER_RATE_CAPTION)
    for error in power.errors:
        reporter.note(f"Power reading unavailable: {error}")
