# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report what each correct answer of a graded run cost in output tokens, time and energy, and the
productivity per watt of its correct answers.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from ..agentx.power import PowerSummary
from ..agentx.run_power import run_power
from ..token_efficiency import (
    ALL_GROUPS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_CORRECT_PCT,
    JOULES_PER_WH,
    Answer,
    TokenEfficiency,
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


def _answers_per_watt_tip(joules: float | None, source: str, row: TokenEfficiency) -> str:
    if not joules:
        return ""
    counted = _count(row.counted_questions, "question")
    return f"{counted} ÷ {joules / JOULES_PER_WH:,.1f} Wh {source} energy{_run_share(row)}"


def _solved_per_watt_tip(joules: float | None, solved_joules: float | None, source: str, row: TokenEfficiency) -> str:
    if not joules or solved_joules is None:
        return ""
    left_out = (joules - solved_joules) / JOULES_PER_WH
    return (
        f"{_count(row.correct_questions, 'question')} ÷ {solved_joules / JOULES_PER_WH:,.1f} Wh {source} energy, "
        f"{left_out:,.1f} Wh of {_count(row.aborted_questions, 'aborted question')} left out by output tokens"
    )


def _tokens_per_watt_tip(joules: float | None, source: str, row: TokenEfficiency) -> str:
    if not joules:
        return ""
    return (
        f"{_count(row.correct_tokens)} output tokens on correct answers ÷ "
        f"{joules / 1000:,.0f} kJ {source} energy{_run_share(row)}"
    )


#: Questions named in one hover text; browsers cut longer ones.
MAX_NAMED_QUESTIONS = 40


def _named(lines: list[str]) -> list[str]:
    more = len(lines) - MAX_NAMED_QUESTIONS
    return [*lines[:MAX_NAMED_QUESTIONS], f"and {more} more, in retries.json"] if more > 0 else lines


def _questions_tip(row: TokenEfficiency) -> str:
    asked = f"{_count(row.questions, 'question')} asked, {_count(row.questions - row.counted_questions)} left out"
    kept = row.counted_questions - row.correct_questions
    if not kept:
        return f"{asked}: those aborted"
    return f"{asked}; {_count(kept)} aborted kept, at least {row.min_correct_pct:g}% being answered correctly"


def _correct_questions_tip(row: TokenEfficiency) -> str:
    solved = [question for question in row.tries if question.correct]
    retried = [f"{q.name}: {q.retries}/{row.max_retries} retries" for q in solved if q.retries]
    first = f"{len(solved) - len(retried)} on the first try: 0/{row.max_retries} retries"
    return "\n".join(
        [f"of {_count(row.questions, 'question')} asked, answered correctly after:", first, *_named(retried)]
    )


def _aborted_questions_tip(row: TokenEfficiency) -> str:
    aborted = [f"{q.name}: {q.retries}/{row.max_retries} retries" for q in row.tries if not q.correct]
    heading = f"of {_count(row.questions, 'question')} asked, not answered correctly after:"
    return "\n".join([heading, *_named(aborted)]) if aborted else "every question was answered"


MEASURES: tuple[Measure, ...] = (
    Measure("answers", "", lambda row: row.answers, 1, "d"),
    Measure("correct answers", "", lambda row: row.correct, 1, "d"),
    Measure(
        "accuracy",
        "%",
        lambda row: row.accuracy,
        100,
        ".1f",
        lambda row: (
            f"{_count(row.graded_correct)} correct ÷ {_count(row.graded, 'answer')}"
            + (" of the MLPerf pass, retries left out" if row.retried_answers else "")
        ),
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
    Measure("questions", "", lambda row: row.counted_questions, 1, "d", _questions_tip),
    Measure(
        "questions answered correctly",
        "",
        lambda row: row.correct_questions,
        1,
        "d",
        _correct_questions_tip,
    ),
    Measure(
        "questions aborted",
        "",
        lambda row: row.aborted_questions,
        1,
        "d",
        _aborted_questions_tip,
    ),
    Measure(
        "answers to questions asked again",
        "",
        lambda row: row.retried_answers,
        1,
        "d",
        lambda row: f"of {_count(row.answers, 'answer')}, those given after the MLPerf pass",
    ),
    Measure(
        "productivity per watt, GPU",
        "questions/h/W",
        lambda row: row.productive_per_gpu_wh,
        1,
        ".3f",
        lambda row: _answers_per_watt_tip(row.gpu_joules, "GPU", row),
    ),
    Measure(
        "productivity per watt, GPU, without aborted questions' energy",
        "questions/h/W",
        lambda row: row.solved_per_gpu_wh,
        1,
        ".3f",
        lambda row: _solved_per_watt_tip(row.gpu_joules, row.solved_gpu_joules, "GPU", row),
    ),
    Measure(
        "correct answers' tokens per watt, GPU",
        "tok/s/W",
        lambda row: row.correct_tokens_per_gpu_joule,
        1,
        ".3f",
        lambda row: _tokens_per_watt_tip(row.gpu_joules, "GPU", row),
    ),
    Measure(
        "productivity per watt, server",
        "questions/h/W",
        lambda row: row.productive_per_server_wh,
        1,
        ".3f",
        lambda row: _answers_per_watt_tip(row.server_joules, "server", row),
    ),
    Measure(
        "productivity per watt, server, without aborted questions' energy",
        "questions/h/W",
        lambda row: row.solved_per_server_wh,
        1,
        ".3f",
        lambda row: _solved_per_watt_tip(row.server_joules, row.solved_server_joules, "server", row),
    ),
    Measure(
        "correct answers' tokens per watt, server",
        "tok/s/W",
        lambda row: row.correct_tokens_per_server_joule,
        1,
        ".3f",
        lambda row: _tokens_per_watt_tip(row.server_joules, "server", row),
    ),
)

#: What each question set of the graded MLPerf tests asks, by the name its evaluation gives it.
QUESTION_SETS = {
    "aime25": "competition maths, graded on the final number",
    "gpqa_diamond": "graduate-level science, graded on the option chosen",
    "livecodebench_v6": "programming problems, graded by running the code",
}

CAPTION = (
    "Per correct answer: every output token, second of the run and watt-hour a group used, wrong "
    "answers' included, divided by its correct answers. Answers are batched, so a group's share of the "
    "run's time and energy is its share of the output tokens; the run's time and energy cover the power "
    "sampling window, from the workload's start to the end of inference, grading outside it left out. "
    "Time to a correct answer is each correct answer's own, from LoadGen issuing its question to the answer, "
    "queueing behind other questions included."
)

PRODUCTIVITY_CAPTION = (
    "Productivity per watt is questions per hour per watt (questions per Wh), over all of the energy used, "
    "wrong answers' included. A question's MLPerf repeats, in order, are its first tries; one that none "
    "of them answers is asked again until an answer is correct, and aborted after {retries} retries. Aborted "
    "questions are left out of the total number of questions, but the energy they used is not; the lines "
    "without aborted questions' energy leave out its share by output tokens too. At least {pct:g}% of the "
    "questions in the total are answered correctly (min_correct_pct). Correct "
    "answers' tokens per watt are their output tokens per second per watt (tokens per joule), whatever that "
    "percentage. Hover over a value to see how it was derived."
)

NO_QUESTIONS_NOTE = (
    "The run did not record which answers repeat a question, so each answer counts as a question of its own."
)


def run_efficiency(
    answers: Sequence[Answer],
    power: PowerSummary | None,
    min_correct_pct: float = DEFAULT_MIN_CORRECT_PCT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[TokenEfficiency]:
    """*answers*' efficiency, with the time and energy *power* measured over its sampling window."""
    if power is None:
        return token_efficiency(answers, min_correct_pct=min_correct_pct, max_retries=max_retries)
    total = run_power(power)
    return token_efficiency(
        answers,
        seconds=total.seconds,
        gpu_joules=total.gpu_joules,
        server_joules=total.server_joules,
        min_correct_pct=min_correct_pct,
        max_retries=max_retries,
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


def question_sets_note(groups: Sequence[str]) -> str:
    """What the table's columns are: *groups*, the test's question sets, then all of them together."""
    sets = "; ".join(f"{group} ({QUESTION_SETS[group]})" if group in QUESTION_SETS else group for group in groups)
    return (
        f"The columns are the question sets used in the test, all answered by the same model: {sets}. "
        f'"{ALL_GROUPS}" covers every question set together.'
    )


def report_token_efficiency(
    reporter,
    answers: Sequence[Answer],
    power: PowerSummary | None,
    min_correct_pct: float = DEFAULT_MIN_CORRECT_PCT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> None:
    """A table of each group's token efficiency, and every answer's, when the run graded its answers."""
    rows = run_efficiency(answers, power, min_correct_pct, max_retries)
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
    if len(rows) > 1:
        reporter.note(question_sets_note([row.group for row in rows if row.group != ALL_GROUPS]))
    reporter.note(CAPTION)
    reporter.note(PRODUCTIVITY_CAPTION.format(pct=min_correct_pct, retries=max_retries))
    if any(answer.question is None for answer in answers):
        reporter.note(NO_QUESTIONS_NOTE)
