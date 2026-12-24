# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report what each correct answer of a graded run cost in output tokens, time and energy, and its
intelligence per watt and per joule.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from ..agentx.power import PowerSummary
from ..token_efficiency import (
    ALL_GROUPS,
    JOULES_PER_WH,
    Answer,
    TokenEfficiency,
    gpu_energy_joules,
    token_efficiency,
)
from .formatting import format_number

__all__ = [
    "MEASURES",
    "Measure",
    "report_token_efficiency",
    "run_efficiency",
    "token_efficiency_rows",
    "token_efficiency_tips",
]


class Measure(NamedTuple):
    """One table row: its value for a group, shown times *scale*, and the hover text deriving it."""

    name: str
    unit: str
    value: Callable[[TokenEfficiency], float | None]
    scale: float
    spec: str
    tip: Callable[[TokenEfficiency], str] = lambda row: ""


def _count(value: float, noun: str = "") -> str:
    """*value* with thousands separators, then *noun*, plural unless *value* is 1."""
    if not noun:
        return f"{value:,.0f}"
    return f"{value:,.0f} {noun}{'' if value == 1 else 's'}"


def _run_share(row: TokenEfficiency) -> str:
    return "" if row.group == ALL_GROUPS else ", its share of the run by output tokens"


def _over_correct(total: str, row: TokenEfficiency) -> str:
    return f"{total}{_run_share(row)} ÷ {_count(row.correct, 'correct answer')}"


def _seconds_tip(row: TokenEfficiency) -> str:
    return _over_correct(f"{row.seconds:,.1f} s of the run", row) if row.seconds is not None else ""


def _energy_tip(joules: float | None, source: str, row: TokenEfficiency) -> str:
    if joules is None:
        return ""
    return _over_correct(f"{joules / JOULES_PER_WH:,.1f} Wh {source} energy ({joules / 1000:,.0f} kJ)", row)


def _power_tip(joules: float | None, source: str, row: TokenEfficiency) -> str:
    if joules is None or not row.seconds:
        return ""
    return f"{joules / 1000:,.0f} kJ {source} energy ÷ {row.seconds:,.1f} s{_run_share(row)}"


def _time_tip(statistic: str, row: TokenEfficiency) -> str:
    times = row.correct_answer_seconds
    if not times:
        return ""
    return (
        f"{statistic} of the times of {_count(len(times), 'correct answer')}, each from its question being "
        f"issued to its answer; {min(times):,.1f} s to {max(times):,.1f} s"
    )


def _ipw_tip(watts: float | None, source: str, row: TokenEfficiency) -> str:
    if row.accuracy is None or not watts:
        return ""
    return f"{row.accuracy:.3f} accuracy ÷ {watts / 1000:.3f} kW mean {source} power of the run"


def _ipj_tip(wh_per_answer: float | None, joules: float | None, source: str, row: TokenEfficiency) -> str:
    if row.accuracy is None or not wh_per_answer or joules is None:
        return ""
    return (
        f"{row.accuracy:.3f} accuracy ÷ {wh_per_answer:.4f} Wh {source} energy per answer "
        f"({joules / JOULES_PER_WH:,.1f} Wh{_run_share(row)} ÷ {_count(row.answers, 'answer')})"
    )


MEASURES: tuple[Measure, ...] = (
    Measure("answers", "", lambda row: row.answers, 1, "d"),
    Measure("correct answers", "", lambda row: row.correct, 1, "d"),
    Measure(
        "accuracy",
        "%",
        lambda row: row.accuracy,
        100,
        ".1f",
        lambda row: f"{_count(row.correct)} correct ÷ {_count(row.answers, 'answer')}",
    ),
    Measure(
        "output tokens / answer",
        "tokens",
        lambda row: row.tokens_per_answer,
        1,
        ".0f",
        lambda row: f"{_count(row.tokens)} output tokens ÷ {_count(row.answers, 'answer')}",
    ),
    Measure(
        "output tokens / correct answer",
        "tokens",
        lambda row: row.tokens_per_correct,
        1,
        ".0f",
        lambda row: (
            f"{_count(row.tokens)} output tokens, wrong answers' included ÷ {_count(row.correct, 'correct answer')}"
        ),
    ),
    Measure(
        "output tokens, mean of a correct answer",
        "tokens",
        lambda row: row.mean_correct_answer_tokens,
        1,
        ".0f",
        lambda row: (
            f"{_count(row.correct_tokens)} output tokens on correct answers ÷ {_count(row.correct, 'correct answer')}"
        ),
    ),
    Measure(
        "output tokens, mean of a wrong answer",
        "tokens",
        lambda row: row.mean_wrong_answer_tokens,
        1,
        ".0f",
        lambda row: f"{_count(row.wrong_tokens)} output tokens on wrong answers ÷ {_count(row.wrong, 'wrong answer')}",
    ),
    Measure(
        "share of output tokens on wrong answers",
        "%",
        lambda row: row.wasted_token_share,
        100,
        ".1f",
        lambda row: f"{_count(row.wrong_tokens)} output tokens on wrong answers ÷ {_count(row.tokens)} output tokens",
    ),
    Measure("run time / correct answer", "s", lambda row: row.seconds_per_correct, 1, ".2f", _seconds_tip),
    Measure(
        "median time to a correct answer",
        "s",
        lambda row: row.median_seconds_to_correct,
        1,
        ".1f",
        lambda row: _time_tip("median", row),
    ),
    Measure(
        "p90 time to a correct answer",
        "s",
        lambda row: row.p90_seconds_to_correct,
        1,
        ".1f",
        lambda row: _time_tip("90th percentile", row),
    ),
    Measure(
        "GPU energy / correct answer",
        "Wh",
        lambda row: row.gpu_wh_per_correct,
        1,
        ".3f",
        lambda row: _energy_tip(row.gpu_joules, "GPU", row),
    ),
    Measure(
        "server energy / correct answer",
        "Wh",
        lambda row: row.server_wh_per_correct,
        1,
        ".3f",
        lambda row: _energy_tip(row.server_joules, "server", row),
    ),
    Measure(
        "GPU power, mean of the run",
        "W",
        lambda row: row.gpu_watts,
        1,
        ".0f",
        lambda row: _power_tip(row.gpu_joules, "GPU", row),
    ),
    Measure(
        "server power, mean of the run",
        "W",
        lambda row: row.server_watts,
        1,
        ".0f",
        lambda row: _power_tip(row.server_joules, "server", row),
    ),
    Measure(
        "intelligence per watt, GPU (IPW)",
        "accuracy/kW",
        lambda row: row.gpu_ipw,
        1e3,
        ".3f",
        lambda row: _ipw_tip(row.gpu_watts, "GPU", row),
    ),
    Measure(
        "intelligence per joule, GPU (IPJ)",
        "accuracy/Wh",
        lambda row: row.gpu_ipj,
        JOULES_PER_WH,
        ".3f",
        lambda row: _ipj_tip(row.gpu_wh_per_answer, row.gpu_joules, "GPU", row),
    ),
    Measure(
        "intelligence per watt, server",
        "accuracy/kW",
        lambda row: row.server_ipw,
        1e3,
        ".3f",
        lambda row: _ipw_tip(row.server_watts, "server", row),
    ),
    Measure(
        "intelligence per joule, server",
        "accuracy/Wh",
        lambda row: row.server_ipj,
        JOULES_PER_WH,
        ".3f",
        lambda row: _ipj_tip(row.server_wh_per_answer, row.server_joules, "server", row),
    ),
)

CAPTION = (
    "Per correct answer: every output token, second of the run and watt-hour a group used, wrong "
    "answers' included, divided by its correct answers. Answers are batched, so a group's share of the "
    "run's time and energy is its share of the output tokens; the run's time and energy cover the power "
    "sampling window, from the workload's start to the poll that saw it finish. Time to a correct answer "
    "is each correct answer's own, from LoadGen issuing its question to the answer, queueing behind "
    "other questions included."
)

IPW_CAPTION = (
    "Intelligence per watt is accuracy divided by the run's mean power in kW, and intelligence per joule "
    'accuracy divided by the energy per answer in Wh (Saad-Falcon et al., "Intelligence per Watt", '
    "arXiv:2511.07885). The run's mean power is shared by every dataset. Intelligence per watt leaves out "
    "how long the run took, so compare serving setups by intelligence per joule. Hover over a value to see "
    "how it was derived."
)


def run_efficiency(answers: Sequence[Answer], power: PowerSummary | None) -> list[TokenEfficiency]:
    """*answers*' efficiency, with the time and energy *power* measured over its sampling window."""
    timeline = power.timeline if power else []
    seconds = timeline[-1].seconds - timeline[0].seconds if len(timeline) > 1 else None
    server = power.server_avg_w if power else None
    return token_efficiency(
        answers,
        seconds=seconds,
        gpu_joules=gpu_energy_joules(timeline),
        server_joules=server * seconds if server is not None and seconds is not None else None,
    )


def token_efficiency_rows(rows: Sequence[TokenEfficiency]) -> list[list[str]]:
    """One ``[measure, unit, value of each group...]`` row per :data:`MEASURES` entry."""
    table = []
    for measure in MEASURES:
        values = [measure.value(row) for row in rows]
        scaled = (format_number(v * measure.scale if v is not None else None, measure.spec) for v in values)
        table.append([measure.name, measure.unit, *scaled])
    return table


def token_efficiency_tips(rows: Sequence[TokenEfficiency]) -> list[list[str]]:
    """The hover text of each :func:`token_efficiency_rows` cell: how a shown value was derived."""
    return [
        ["", "", *(measure.tip(row) if measure.value(row) is not None else "" for row in rows)] for measure in MEASURES
    ]


def report_token_efficiency(reporter, answers: Sequence[Answer], power: PowerSummary | None) -> None:
    """A table of each group's token efficiency, and every answer's, when the run graded its answers."""
    rows = run_efficiency(answers, power)
    if not rows:
        return
    headers = ["measure", "unit", *(row.group for row in rows)]
    reporter.table(
        headers,
        token_efficiency_rows(rows),
        title="Token efficiency",
        left={0, 1},
        tips=token_efficiency_tips(rows),
    )
    reporter.note(CAPTION)
    reporter.note(IPW_CAPTION)
