# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
A run's total power over time and energy, from what a
:class:`~production_test_framework.agentx.power.PowerSampler` measured.
"""

import itertools
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .power import GpuSample, PowerSummary

__all__ = ["RunPower", "gpu_energy_joules", "run_power"]

#: ``(seconds, watts)`` readings over a run.
Points = list[tuple[float, float]]


@dataclass(frozen=True)
class RunPower:
    """
    The total of the GPUs' power over the run, only at samples where all of them were read, the
    server's wall power, and the energy of each; None where not measured. *seconds* is the time from
    the first sample to the last.
    """

    seconds: float | None
    gpu_watts: Points
    server_watts: Points
    gpu_joules: float | None
    server_joules: float | None

    @property
    def gpu_avg_w(self) -> float | None:
        return statistics.mean(watts for _, watts in self.gpu_watts) if self.gpu_watts else None


def _energy(points: Points) -> float | None:
    """The joules under *points* by the trapezoidal rule, or None with fewer than two."""
    if len(points) < 2:
        return None
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in itertools.pairwise(points))


def _gpu_points(timeline: Sequence[GpuSample]) -> dict[int, Points]:
    """Each GPU's power readings, by index."""
    points: dict[int, Points] = {}
    for sample in timeline:
        for gpu in sample.gpus:
            if gpu.power_w is not None:
                points.setdefault(gpu.index, []).append((sample.seconds, gpu.power_w))
    return points


def gpu_energy_joules(timeline: Sequence[GpuSample]) -> float | None:
    """The energy every GPU drew over *timeline*, each integrated over its own readings, summed."""
    energies = [energy for points in _gpu_points(timeline).values() if (energy := _energy(points)) is not None]
    return sum(energies) if energies else None


def run_power(power: PowerSummary) -> RunPower:
    """*power*'s totals; server energy is mean power over the run where no sample has its wall power."""
    timeline = power.timeline
    seconds = timeline[-1].seconds - timeline[0].seconds if len(timeline) > 1 else None
    gpus = [dict(points) for points in _gpu_points(timeline).values()]
    server = [(sample.seconds, sample.server_w) for sample in timeline if sample.server_w is not None]
    server_joules = _energy(server)
    if not server and power.server_avg_w is not None and seconds is not None:
        server_joules = power.server_avg_w * seconds
    return RunPower(
        seconds=seconds,
        gpu_watts=[
            (sample.seconds, sum(points[sample.seconds] for points in gpus))
            for sample in timeline
            if gpus and all(sample.seconds in points for points in gpus)
        ],
        server_watts=server,
        gpu_joules=gpu_energy_joules(timeline),
        server_joules=server_joules,
    )
