# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the GPU and server power readings."""

from unittest.mock import patch

import pytest

from production_test_framework.agentx.power import (
    NEEDS_SUDO,
    GpuReading,
    GpuSample,
    PowerReadingUnavailable,
    PowerSampler,
    PowerSummary,
    SudoRequired,
    amd_power_limits,
    gpu_power_watts,
    gpu_readings,
    server_power_watts,
)
from production_test_framework.gpus import AMD
from production_test_framework.host import Host
from production_test_framework.reporting.power import gpu_activity_figure, power_summary_rows, report_power
from production_test_framework.ssh import CommandResult

AMD_POWER = """{"gpu_data": [
  {"gpu": 0, "power": {"socket_power": {"value": 16, "unit": "W"}}},
  {"gpu": 1, "power": {"socket_power": {"value": 210, "unit": "W"}}}
]}"""
AMD_METRIC = """{"gpu_data": [
  {"gpu": 0, "power": {"socket_power": {"value": 163, "unit": "W"}},
   "usage": {"gfx_activity": {"value": 100, "unit": "%"}, "umc_activity": {"value": 32, "unit": "%"}}},
  {"gpu": 1, "power": {"socket_power": {"value": 40, "unit": "W"}}, "usage": {"gfx_activity": "N/A"}}
]}"""
AMD_LIMIT = """{"gpu_data": [
  {"gpu": 0, "limit": {"ppt0": {"socket_power_limit": {"value": 300, "unit": "W"}}}},
  {"gpu": 1, "limit": {"ppt0": {"socket_power_limit": "N/A"}}}
]}"""

DCMI_OUTPUT = """
    Instantaneous power reading:                   225 Watts
    Minimum during sampling period:                225 Watts
    Maximum during sampling period:                225 Watts
    Average power reading over sample period:      225 Watts
    Power reading state is:                   activated
"""


def _patched(*results):
    return patch("production_test_framework.host.run_command", side_effect=list(results))


def _by_command(gpu: list[CommandResult], server: list[CommandResult] = ()):
    """Answer nvidia-smi and ipmitool from their own queues, as the sampler reads them at once."""
    queues = {"nvidia-smi": list(gpu), "ipmitool": list(server)}

    def run(argv, *args, **kwargs):
        return queues["ipmitool" if "ipmitool" in argv else "nvidia-smi"].pop(0)

    return patch("production_test_framework.host.run_command", side_effect=run)


def amd_power_limits_from(text: str) -> dict[int, float | None]:
    with _patched(CommandResult(0, text, "")):
        return amd_power_limits()


class TestGpuPower:
    def test_reads_draw_and_limit_per_gpu(self):
        with _patched(CommandResult(0, "5.03, 70.00\n61.2, 70.00", "")):
            assert gpu_power_watts() == [(5.03, 70.0), (61.2, 70.0)]

    def test_missing_nvidia_smi_names_the_command(self):
        with _patched(CommandResult(-1, "", "nvidia-smi not found in PATH")):
            with pytest.raises(PowerReadingUnavailable) as exc:
                gpu_power_watts()
        assert exc.value.command.startswith("nvidia-smi")

    def test_reads_amd_socket_power_and_its_limit(self):
        with _patched(CommandResult(0, AMD_POWER, ""), CommandResult(0, AMD_LIMIT, "")) as run:
            assert gpu_power_watts(vendor=AMD) == [(16.0, 300.0), (210.0, None)]
        assert run.call_args_list[0].args[0][:3] == ["amd-smi", "metric", "--power"]

    def test_the_sampler_reads_its_vendors_gpus(self):
        sampler = PowerSampler(vendor=AMD)
        with _patched(CommandResult(0, AMD_LIMIT, ""), CommandResult(0, AMD_POWER, "")):
            sampler._sample()
        summary = sampler.stop()
        assert (summary.gpu_count, summary.gpu_avg_w, summary.gpu_limit_w) == (2, 113, 300)

    def test_the_sampler_reads_amd_caps_once(self):
        sampler = PowerSampler(vendor=AMD)
        with _patched(*(CommandResult(0, text, "") for text in (AMD_LIMIT, AMD_POWER, AMD_POWER))) as run:
            sampler._sample()
            sampler._sample()
        assert [call.args[0][1] for call in run.call_args_list] == ["static", "metric", "metric"]
        assert sampler.stop().samples == 2

    def test_amd_draw_falls_back_to_the_average_when_socket_power_is_na(self):
        power = '{"gpu_data": [{"gpu": 0, "power": {"socket_power": "N/A", "average_socket_power": "95 W"}}]}'
        with _patched(CommandResult(0, power, ""), CommandResult(0, AMD_LIMIT, "")):
            assert gpu_power_watts(vendor=AMD) == [(95.0, 300.0)]

    def test_amd_cap_falls_back_past_na(self):
        limit = '{"gpu_data": [{"gpu": 0, "limit": {"ppt0": {"socket_power_limit": "N/A"}, "max_power": 250}}]}'
        assert amd_power_limits_from(limit) == {0: 250.0}


class TestServerPower:
    def test_parses_the_instantaneous_reading(self):
        with _patched(CommandResult(0, DCMI_OUTPUT, "")) as run:
            assert server_power_watts() == 225.0
        assert run.call_args.args[0][:2] == ["sudo", "-n"]

    def test_sudo_needing_a_password_is_unavailable(self):
        with _patched(CommandResult(1, "", "sudo: a password is required")):
            with pytest.raises(SudoRequired) as exc:
                server_power_watts()
        assert exc.value.command == "sudo ipmitool dcmi power reading"
        assert "password is required" in exc.value.reason

    def test_reads_another_host_over_ssh(self):
        with _patched(CommandResult(0, DCMI_OUTPUT, "")) as run:
            assert server_power_watts(Host("gpu-node")) == 225.0
        argv = run.call_args.args[0]
        assert argv[0] == "ssh" and argv[-1] == "sudo -n ipmitool dcmi power reading"

    def test_remote_sudo_needing_a_password_is_still_a_sudo_problem(self):
        with _patched(CommandResult(1, "", "sudo: a password is required")):
            with pytest.raises(SudoRequired):
                server_power_watts(Host("gpu-node"))

    def test_a_bmc_failure_is_not_a_sudo_problem(self):
        with _patched(CommandResult(1, "", "Could not open device at /dev/ipmi0")):
            with pytest.raises(PowerReadingUnavailable) as exc:
                server_power_watts()
        assert not isinstance(exc.value, SudoRequired)


class TestPowerSampler:
    def test_summarises_gpu_and_server_samples(self):
        sampler = PowerSampler(server=True)
        with _by_command(
            [
                CommandResult(0, "0, 10, 70, 50, 5\n1, 20, 70, 70, 15", ""),
                CommandResult(0, "0, 30, 70, 90, 25\n1, 40, 70, 100, 35", ""),
            ],
            [
                CommandResult(0, DCMI_OUTPUT, ""),
                CommandResult(
                    0,
                    DCMI_OUTPUT.replace(
                        "Instantaneous power reading:                   225", "Instantaneous power reading: 275"
                    ),
                    "",
                ),
            ],
        ):
            sampler._sample()
            sampler._sample()
        summary = sampler.stop()

        assert (summary.samples, summary.gpu_count, summary.gpu_limit_w) == (2, 2, 70)
        assert (summary.gpu_avg_w, summary.gpu_max_w) == (25, 35)
        assert (summary.server_avg_w, summary.server_max_w) == (250, 275)
        assert (summary.gpu_busy_avg_pct, summary.gpu_busy_max_pct, summary.gpu_memory_busy_avg_pct) == (77.5, 95, 20)
        assert [sample.gpus[1].busy_pct for sample in summary.timeline] == [70, 100]
        assert summary.errors == []

    def test_a_second_start_summarises_only_its_own_samples(self):
        sampler = PowerSampler()
        with patch.object(sampler, "_run"):
            with _patched(*[CommandResult(0, "0, 10, 70, 50, 5", "")] * 2):
                sampler.start()
                sampler._sample()
                sampler._sample()
            sampler.stop()
            with _patched(CommandResult(0, "0, 30, 70, 90, 25", "")):
                sampler.start()
                sampler._sample()
            summary = sampler.stop()
        assert (summary.samples, summary.gpu_avg_w, len(summary.timeline)) == (1, 30, 1)

    def test_samples_the_given_host(self):
        sampler = PowerSampler(host=Host("gpu-node"))
        with _patched(CommandResult(0, "0, 10, 70, 0, 0", "")) as run:
            sampler._sample()
        assert run.call_args.args[0][0] == "ssh"
        assert sampler.stop().gpu_avg_w == 10

    def test_errors_are_recorded_once(self):
        sampler = PowerSampler(server=True)
        failure = CommandResult(1, "", "sudo: a password is required")
        reading = CommandResult(0, "0, 10, 70, 0, 0", "")
        with _by_command([reading, reading], [failure, failure]):
            sampler._sample()
            sampler._sample()
        summary = sampler.stop()
        assert summary.server_avg_w is None
        assert len(summary.errors) == 1

    def test_rows_say_what_was_not_measured(self):
        rows = {row[0]: row[1] for row in power_summary_rows(PowerSampler().stop())}
        assert rows["server wall power mean"] == "not measured"

    def test_rows_say_why_server_power_was_not_measured(self):
        rows = {row[0]: row[1] for row in power_summary_rows(PowerSampler(server_unavailable=NEEDS_SUDO).stop())}
        assert rows["server wall power mean"] == rows["server wall power max"] == "need sudo privileges"


class TestGpuReadings:
    def test_nvidia_reads_power_and_activity_per_gpu(self):
        with _patched(CommandResult(0, "0, 61.2, 70.00, 98, 41\n1, 5.03, 70.00, [N/A], [N/A]", "")):
            assert gpu_readings() == [GpuReading(0, 61.2, 70.0, 98.0, 41.0), GpuReading(1, 5.03, 70.0, None, None)]

    def test_amd_reads_gfx_and_memory_activity(self):
        with _patched(CommandResult(0, AMD_METRIC, ""), CommandResult(0, AMD_LIMIT, "")) as run:
            readings = gpu_readings(vendor=AMD)
        assert readings == [GpuReading(0, 163.0, 300.0, 100.0, 32.0), GpuReading(1, 40.0, None, None, None)]
        assert {"--power", "--usage"} <= set(run.call_args_list[0].args[0])

    def test_no_gpus_listed(self):
        with _patched(CommandResult(0, "", "")):
            with pytest.raises(PowerReadingUnavailable, match="reported no GPUs"):
                gpu_readings()


def _summary(*samples: tuple[float, list[GpuReading]], limit: float | None = 300.0) -> PowerSummary:
    return PowerSummary(gpu_limit_w=limit, timeline=[GpuSample(seconds, tuple(gpus)) for seconds, gpus in samples])


class TestGpuActivityReport:
    def test_rows_add_busy_and_memory_busy_to_one_decimal(self):
        summary = PowerSummary(gpu_busy_avg_pct=97.3607, gpu_busy_max_pct=100)
        rows = {row[0]: row[1:] for row in power_summary_rows(summary)}
        assert rows["GPU busy mean"] == ["97.4", "%"]
        assert rows["GPU busy max"] == ["100.0", "%"]
        assert rows["GPU memory busy mean"] == ["not measured", "%"]

    def test_figure_draws_each_gpu_and_their_mean(self):
        figure = gpu_activity_figure(
            _summary(
                (0.0, [GpuReading(0, 100.0, 300.0, 90.0, 30.0), GpuReading(1, 50.0, 300.0, 10.0, 10.0)]),
                (60.0, [GpuReading(0, 120.0, 300.0, 100.0, 40.0), GpuReading(1, 60.0, 300.0, 20.0, 20.0)]),
            )
        )
        assert figure.count("<figure") == 3
        assert figure.count("class='cs1'") == 3 * 2 + 1, "two GPU lines per panel, plus the legend's"
        assert "<title>GPU 1</title>" in figure and "<title>mean of the GPUs</title>" in figure
        assert ">300<" in figure, "the power axis runs to the GPUs' cap"

    def test_a_measure_no_gpu_reports_is_left_out(self):
        figure = gpu_activity_figure(
            _summary((0.0, [GpuReading(0, 100.0, busy_pct=50.0)]), (5.0, [GpuReading(0, 110.0, busy_pct=60.0)]))
        )
        assert "GPU busy" in figure and "GPU memory busy" not in figure

    def test_no_figure_from_one_sample(self):
        assert gpu_activity_figure(_summary((0.0, [GpuReading(0, 100.0, busy_pct=50.0)]))) == ""

    def test_report_power_adds_the_figure_and_says_what_busy_means(self):
        class Reporter:
            def __init__(self):
                self.calls = []

            def table(self, *args, **kwargs):
                self.calls.append(("table", kwargs["title"]))

            def figure(self, markup, *, title=""):
                self.calls.append(("figure", title))

            def note(self, text):
                self.calls.append(("note", text[:4]))

        reporter = Reporter()
        report_power(
            reporter, _summary((0.0, [GpuReading(0, 1.0, busy_pct=1.0)]), (5.0, [GpuReading(0, 2.0, busy_pct=2.0)]))
        )
        assert reporter.calls == [
            ("table", "Measured power"),
            ("figure", "Power over time"),
            ("note", "Powe"),
            ("figure", "GPU activity"),
            ("note", "Busy"),
        ]
