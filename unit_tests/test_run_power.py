# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
import time
from dataclasses import replace
from unittest.mock import patch

from production_test_framework.agentx.power import GpuReading, GpuSample, PowerSampler, PowerSummary
from production_test_framework.agentx.run_power import run_power
from production_test_framework.reporting.power import power_over_time_figure, power_summary_rows


def _sample(seconds: float, *watts: float, server: float | None = None) -> GpuSample:
    return GpuSample(seconds, tuple(GpuReading(i, w) for i, w in enumerate(watts)), server_w=server)


RUN = PowerSummary(timeline=[_sample(s, 300.0, 100.0, server=900.0) for s in (0.0, 1800.0, 3600.0)])


class TestRunPower:
    def test_adds_the_gpus_up(self):
        total = run_power(RUN)
        assert (total.seconds, total.gpu_avg_w) == (3600.0, 400.0)
        assert (total.gpu_joules, total.server_joules) == (400.0 * 3600, 900.0 * 3600)

    def test_a_gpu_missed_in_a_sample_is_no_drop_in_power_or_energy(self):
        total = run_power(PowerSummary(timeline=[RUN.timeline[0], _sample(1800.0, 300.0), RUN.timeline[2]]))
        assert total.gpu_watts == [(0.0, 400.0), (3600.0, 400.0)]
        assert (total.gpu_joules, total.server_joules) == (400.0 * 3600, 900.0 * 3600)

    def test_nothing_sampled(self):
        total = run_power(PowerSummary())
        assert (total.seconds, total.gpu_watts, total.gpu_joules, total.server_joules) == (None, [], None, None)

    def test_the_sampler_keeps_each_samples_wall_power(self):
        sampler = PowerSampler(server=True)
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[GpuReading(0, 50.0)]),
            patch("production_test_framework.agentx.power.server_power_watts", return_value=500.0),
        ):
            sampler._sample()
        assert [sample.server_w for sample in sampler.stop().timeline] == [500.0]


class TestUntil:
    def test_leaves_out_what_was_sampled_later(self):
        run = replace(RUN, timeline=[*RUN.timeline, _sample(5400.0, 1.0, 1.0, server=1.0)], started=100.0)
        cut = run.until(3700.0)
        assert (cut.samples, cut.gpu_avg_w, cut.server_avg_w, cut.server_max_w) == (3, 200.0, 900.0, 900.0)
        assert run_power(cut).gpu_joules == 400.0 * 3600

    def test_keeps_everything_without_an_end_or_a_start(self):
        assert RUN.until(5.0) is RUN
        assert replace(RUN, started=0.0).until(None).timeline == RUN.timeline

    def test_without_cuts_a_gap_out_and_closes_it(self):
        run = replace(RUN, timeline=[_sample(s, w) for s, w in ((0, 9.0), (10, 9.0), (50, 1.0), (90, 5.0), (100, 5.0))])
        cut = replace(run, started=1000.0).without(1010.0, 1090.0)
        assert [(s.seconds, s.gpus[0].power_w) for s in cut.timeline] == [(0, 9.0), (10, 9.0), (10.0, 5.0), (20.0, 5.0)]
        assert (cut.samples, run_power(cut).gpu_joules) == (4, 90.0 + 50.0)
        assert run.without(1010.0, 1090.0) is run

    def test_the_sampler_says_when_it_started(self):
        sampler = PowerSampler()
        with patch.object(sampler, "_run"):
            before = time.monotonic()
            sampler.start()
        assert before <= sampler.stop().started <= time.monotonic()


class TestRunPowerReport:
    def test_the_summary_has_the_energy_of_the_run(self):
        rows = {row[0]: row[1:] for row in power_summary_rows(RUN)}
        assert rows["sampling window"] == ["3,600.0", "s"]
        assert rows["total GPU power mean"] == ["400.0", "W"]
        assert rows["total GPU energy of the run"] == ["400.0", "Wh"]
        assert rows["total server energy of the run"] == ["900.0", "Wh"]

    def test_the_figure_draws_the_gpus_and_the_server(self):
        figure = power_over_time_figure(RUN)
        assert figure.count("<figure") == 1
        assert "GPUs, total" in figure and "server wall power" in figure

    def test_no_figure_from_one_sample(self):
        assert power_over_time_figure(PowerSummary(timeline=RUN.timeline[:1])) == ""
