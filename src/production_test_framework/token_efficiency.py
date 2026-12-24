# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Token efficiency: what each correct answer cost in output tokens, time and energy.

A graded run's answers (each one's group, whether it was correct and the tokens generated for it)
are combined with the run's duration and the energy a power sampler measured. Answers are batched,
so a group's share of the run's time and energy is its share of the tokens generated. Where each
answer's own time is known, from its question being issued to its answer, a group also has the
median and 90th percentile of its correct answers' times.

Intelligence per watt (IPW) and per joule (IPJ) follow Saad-Falcon et al., "Intelligence per
Watt" (arXiv:2511.07885): accuracy over the run's mean power, shared by every group, and
accuracy over the energy per answer, each group's share over its answers.
"""

import itertools
import json
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .agentx.power import GpuSample

__all__ = [
    "ALL_GROUPS",
    "JOULES_PER_WH",
    "Answer",
    "TokenEfficiency",
    "gpu_energy_joules",
    "read_graded_answers",
    "token_efficiency",
]

#: The group name of the row covering every answer.
ALL_GROUPS = "all"

JOULES_PER_WH = 3600.0


@dataclass(frozen=True)
class Answer:
    """
    One graded answer: its sample, its group (e.g. the dataset), whether it was correct, its output
    tokens, and the seconds from its question being issued to its answer, where known.
    """

    sample: int
    group: str
    correct: bool
    tokens: int
    seconds: float | None = None


@dataclass(frozen=True)
class TokenEfficiency:
    """One group's answers, with the time and energy apportioned to them; None where not measured."""

    group: str
    answers: int
    correct: int
    tokens: int
    correct_tokens: int
    seconds: float | None = None
    gpu_joules: float | None = None
    server_joules: float | None = None
    correct_answer_seconds: tuple[float, ...] = ()
    gpu_watts: float | None = None
    server_watts: float | None = None

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.answers if self.answers else None

    @property
    def tokens_per_answer(self) -> float | None:
        return self.tokens / self.answers if self.answers else None

    @property
    def tokens_per_correct(self) -> float | None:
        """Every output token of the group, wrong answers' included, per correct answer."""
        return self.tokens / self.correct if self.correct else None

    @property
    def wrong(self) -> int:
        return self.answers - self.correct

    @property
    def wrong_tokens(self) -> int:
        return self.tokens - self.correct_tokens

    @property
    def mean_correct_answer_tokens(self) -> float | None:
        """The mean length of a correct answer, in output tokens."""
        return _per(self.correct_tokens, self.correct)

    @property
    def mean_wrong_answer_tokens(self) -> float | None:
        """The mean length of a wrong answer, in output tokens."""
        return _per(self.wrong_tokens, self.wrong)

    @property
    def wasted_token_share(self) -> float | None:
        """The share of the group's output tokens spent on wrong answers."""
        return self.wrong_tokens / self.tokens if self.tokens else None

    @property
    def seconds_per_correct(self) -> float | None:
        return self._per_correct(self.seconds)

    @property
    def gpu_wh_per_correct(self) -> float | None:
        return self._per_correct(self.gpu_joules, JOULES_PER_WH)

    @property
    def server_wh_per_correct(self) -> float | None:
        return self._per_correct(self.server_joules, JOULES_PER_WH)

    @property
    def gpu_wh_per_answer(self) -> float | None:
        return _per(self.gpu_joules / JOULES_PER_WH if self.gpu_joules else None, self.answers)

    @property
    def server_wh_per_answer(self) -> float | None:
        return _per(self.server_joules / JOULES_PER_WH if self.server_joules else None, self.answers)

    @property
    def median_seconds_to_correct(self) -> float | None:
        """The median time from a question being issued to a correct answer."""
        return statistics.median(self.correct_answer_seconds) if self.correct_answer_seconds else None

    @property
    def p90_seconds_to_correct(self) -> float | None:
        times = self.correct_answer_seconds
        if len(times) < 2:
            return times[0] if times else None
        return statistics.quantiles(times, n=10, method="inclusive")[-1]

    @property
    def gpu_ipw(self) -> float | None:
        """Accuracy per watt of the run's mean GPU power."""
        return _per(self.accuracy, self.gpu_watts)

    @property
    def gpu_ipj(self) -> float | None:
        """Accuracy per joule of GPU energy per answer."""
        return _per(self.accuracy, self.gpu_joules / self.answers if self.gpu_joules and self.answers else None)

    @property
    def server_ipw(self) -> float | None:
        return _per(self.accuracy, self.server_watts)

    @property
    def server_ipj(self) -> float | None:
        return _per(self.accuracy, self.server_joules / self.answers if self.server_joules and self.answers else None)

    @property
    def correct_per_gpu_wh(self) -> float | None:
        return self.correct / (self.gpu_joules / JOULES_PER_WH) if self.gpu_joules else None

    def _per_correct(self, total: float | None, scale: float = 1.0) -> float | None:
        return total / scale / self.correct if total is not None and self.correct else None


def _per(value: float | None, divisor: float | None) -> float | None:
    return value / divisor if value is not None and divisor else None


def gpu_energy_joules(timeline: Sequence[GpuSample]) -> float | None:
    """The energy every GPU drew over *timeline*, summed across GPUs, by the trapezoidal rule."""
    points = [
        (sample.seconds, sum(watts))
        for sample in timeline
        if (watts := [gpu.power_w for gpu in sample.gpus if gpu.power_w is not None])
    ]
    if len(points) < 2:
        return None
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in itertools.pairwise(points))


def token_efficiency(
    answers: Iterable[Answer],
    seconds: float | None = None,
    gpu_joules: float | None = None,
    server_joules: float | None = None,
) -> list[TokenEfficiency]:
    """Each group's efficiency, by group name, then every answer's as :data:`ALL_GROUPS`; [] without answers."""
    answers = list(answers)
    gpu_watts = _per(gpu_joules, seconds)
    server_watts = _per(server_joules, seconds)
    total_tokens = sum(answer.tokens for answer in answers)
    groups = sorted({answer.group for answer in answers})

    def share(value: float | None, tokens: int) -> float | None:
        return value * tokens / total_tokens if value is not None and total_tokens else None

    def summary(group: str, members: list[Answer]) -> TokenEfficiency:
        tokens = sum(answer.tokens for answer in members)
        return TokenEfficiency(
            group=group,
            answers=len(members),
            correct=sum(answer.correct for answer in members),
            tokens=tokens,
            correct_tokens=sum(answer.tokens for answer in members if answer.correct),
            seconds=share(seconds, tokens),
            gpu_joules=share(gpu_joules, tokens),
            server_joules=share(server_joules, tokens),
            correct_answer_seconds=tuple(a.seconds for a in members if a.correct and a.seconds is not None),
            gpu_watts=gpu_watts,
            server_watts=server_watts,
        )

    if not answers:
        return []
    rows = [summary(group, [a for a in answers if a.group == group]) for group in groups]
    return [*rows, summary(ALL_GROUPS, answers)] if len(rows) > 1 else [summary(ALL_GROUPS, answers)]


def read_graded_answers(path: Path) -> list[Answer]:
    """
    The answers in an evaluation's results file, whose ``detailed_results`` list each answer's
    ``qsl_idx``, ``dataset``, ``is_correct`` and ``token_count``; [] when it has none.
    """
    try:
        details = json.loads(path.read_text(encoding="utf-8")).get("detailed_results") or []
        return [
            Answer(int(item["qsl_idx"]), str(item["dataset"]), bool(item["is_correct"]), int(item["token_count"]))
            for item in details
        ]
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        return []
