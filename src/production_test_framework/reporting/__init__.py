# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2025 Delos Data, Inc.
"""
One result report per run, in HTML or Markdown.

A suite turns the report on from its root ``conftest.py``::

    pytest_plugins = ["production_test_framework.reporting.report_plugin"]

and a run writes one with ``--report-file build/report.html``. Tests take the ``reporter``
fixture and add tables to it; everything else -- the header, the environment, the per-category
results and the failure summary -- is assembled from what pytest already knows.

The submodules are layered so a caller only imports what it needs:

* :mod:`~.formatting` -- numbers, tables and the status vocabulary. Knows nothing of pytest.
* :mod:`~.report` -- the :class:`Reporter`, which assembles and writes the report.
* :mod:`~.report_plugin` -- the pytest plugin: the report's options, the ``reporter``
  fixture, and the hooks that feed pytest's results into the :class:`Reporter`.
* :mod:`~.environment` -- rows describing the runner, the checkout, the GPUs and the profile.
* :mod:`~.workload` -- the configuration and result tables for a finished workload.
* :mod:`~.agentx` -- the configuration, result tables and plots of an AgentX run.
* :mod:`~.mlperf` -- the configuration and result tables of an MLPerf run.
* :mod:`~.power` -- the power, GPU activity and vLLM KV cache use sampled during a run.
* :mod:`~.kv_cache` -- each vLLM worker's KV cache usage and transfers during a run, and its Mooncake store.
* :mod:`~.cached_tokens` -- TTFT against the prompt tokens each request found cached.
* :mod:`~.assets` -- the header logo, embedded into the report file itself.
"""

from .agentx import report_agentx_configuration, report_agentx_result
from .assets import Logo, load_logo
from .environment import (
    benchmark_option_rows,
    ci_rows,
    command_output,
    display_path,
    git_rows,
    gpu_rows,
    profile_host,
    profile_rows,
    run_rows,
    runner_rows,
    selection_rows,
)
from .formatting import (
    COMPACT_DECIMALS,
    SIGNIFICANT_DECIMALS,
    ReportFormat,
    Table,
    convert_time,
    format_cell,
    format_delta,
    format_duration,
    format_for_unit,
    format_number,
    format_value,
    render_table,
    render_table_html,
    render_table_markdown,
)
from .kv_cache import kv_cache_usage_rows, kv_transfer_rows, report_kv_cache
from .mlperf import report_mlperf_configuration, report_mlperf_result
from .power import (
    gpu_activity_figure,
    kv_cache_figure,
    power_over_time_figure,
    power_summary_rows,
    report_power,
)
from .report import DEFAULT_TITLE, Reporter
from .report_plugin import ReportPlugin
from .workload import report_workload_result, traffic_shape, workload_label

__all__ = [
    "COMPACT_DECIMALS",
    "DEFAULT_TITLE",
    "SIGNIFICANT_DECIMALS",
    "Logo",
    "ReportFormat",
    "ReportPlugin",
    "Reporter",
    "Table",
    "benchmark_option_rows",
    "ci_rows",
    "command_output",
    "convert_time",
    "display_path",
    "format_cell",
    "format_delta",
    "format_duration",
    "format_for_unit",
    "format_number",
    "format_value",
    "git_rows",
    "gpu_activity_figure",
    "gpu_rows",
    "kv_cache_figure",
    "kv_cache_usage_rows",
    "kv_transfer_rows",
    "load_logo",
    "power_over_time_figure",
    "power_summary_rows",
    "profile_host",
    "profile_rows",
    "render_table",
    "render_table_html",
    "render_table_markdown",
    "report_agentx_configuration",
    "report_agentx_result",
    "report_kv_cache",
    "report_mlperf_configuration",
    "report_mlperf_result",
    "report_power",
    "report_workload_result",
    "run_rows",
    "runner_rows",
    "selection_rows",
    "traffic_shape",
    "workload_label",
]
