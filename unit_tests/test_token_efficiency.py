# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
import json
from unittest.mock import MagicMock

import pytest

from production_test_framework.agentx.power import GpuReading, GpuSample, PowerSummary
from production_test_framework.agentx.run_power import gpu_energy_joules
from production_test_framework.reporting.token_efficiency import (
    MEASURES,
    NO_QUESTIONS_NOTE,
    report_token_efficiency,
    run_efficiency,
    token_efficiency_rows,
    token_efficiency_tips,
)
from production_test_framework.token_efficiency import (
    ALL_GROUPS,
    Answer,
    TokenEfficiency,
    read_graded_answers,
    token_efficiency,
)
from production_test_framework.workload.mlperf_workload import BENCHMARKS

ANSWERS = [
    Answer(0, "aime25", True, 100),
    Answer(1, "aime25", False, 300),
    Answer(2, "gpqa", True, 50),
    Answer(3, "gpqa", True, 50),
]


def _sample(seconds: float, *watts: float | None) -> GpuSample:
    return GpuSample(seconds, tuple(GpuReading(i, power_w=w) for i, w in enumerate(watts)))


class TestTokenEfficiency:
    def test_each_group_then_all(self):
        rows = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=5000.0, server_joules=10000.0)
        assert [row.group for row in rows] == ["aime25", "gpqa", ALL_GROUPS]
        aime, gpqa, total = rows
        assert (aime.answers, aime.correct, aime.tokens, aime.correct_tokens) == (2, 1, 400, 100)
        assert (total.answers, total.correct, total.tokens) == (4, 3, 500)

    def test_time_and_energy_follow_the_token_share(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=5000.0)
        assert (aime.seconds, gpqa.seconds, total.seconds) == (80.0, 20.0, 100.0)
        assert (aime.gpu_joules, gpqa.gpu_joules) == (4000.0, 1000.0)
        assert aime.server_joules is None

    def test_per_correct_answer(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=7200.0, server_joules=14400.0)
        assert aime.tokens_per_correct == 400
        assert aime.wasted_token_share == 0.75
        assert aime.seconds_per_correct == 80.0
        assert total.gpu_wh_per_correct == 2 / 3
        assert gpqa.server_wh_per_correct == 0.4
        assert total.productive_per_gpu_wh == 1.5

    def test_one_group_gives_only_the_total(self):
        rows = token_efficiency([Answer(0, "gpqa", True, 10)])
        assert [row.group for row in rows] == [ALL_GROUPS]

    def test_time_to_a_correct_answer_takes_only_correct_timed_answers(self):
        answers = [
            *(Answer(i, "gpqa", True, 10, float(seconds)) for i, seconds in enumerate([10, 20, 30, 40, 50])),
            Answer(5, "gpqa", False, 10, 500.0),
            Answer(6, "gpqa", True, 10),
        ]
        [total] = token_efficiency(answers)
        assert total.correct_answer_seconds == (10.0, 20.0, 30.0, 40.0, 50.0)
        assert total.median_seconds_to_correct == 30.0
        assert total.p90_seconds_to_correct == 46.0

    def test_time_to_a_correct_answer_with_one_or_no_times(self):
        [one] = token_efficiency([Answer(0, "gpqa", True, 10, 7.0)])
        assert (one.median_seconds_to_correct, one.p90_seconds_to_correct) == (7.0, 7.0)
        [none] = token_efficiency([Answer(0, "gpqa", True, 10)])
        assert (none.median_seconds_to_correct, none.p90_seconds_to_correct) == (None, None)

    def test_no_answers(self):
        assert token_efficiency([]) == []

    def test_no_correct_answer_leaves_per_correct_empty(self):
        row = TokenEfficiency(
            "x", answers=2, correct=0, tokens=10, correct_tokens=0, seconds=5.0, gpu_joules=9.0, graded=2
        )
        assert row.accuracy == 0
        assert (row.tokens_per_correct, row.seconds_per_correct, row.gpu_wh_per_correct) == (None, None, None)
        assert row.productive_per_gpu_wh == 0


class TestGpuEnergy:
    def test_sums_gpus_and_integrates_over_time(self):
        timeline = [_sample(0.0, 100.0, 100.0), _sample(2.0, 200.0, 200.0), _sample(4.0, 200.0, 200.0)]
        assert gpu_energy_joules(timeline) == 300.0 * 2 + 400.0 * 2

    def test_skips_samples_without_readings(self):
        assert gpu_energy_joules([_sample(0.0, 50.0), _sample(1.0, None), _sample(2.0, 50.0)]) == 100.0

    def test_needs_two_samples(self):
        assert gpu_energy_joules([_sample(0.0, 50.0)]) is None


class TestReadGradedAnswers:
    def test_reads_detailed_results(self, tmp_path):
        path = tmp_path / "accuracy.json"
        detail = {"qsl_idx": 7, "dataset": "gpqa_diamond", "is_correct": True, "token_count": 812, "seq_id": 1}
        path.write_text(json.dumps({"summary": {}, "detailed_results": [detail]}))
        assert read_graded_answers(path) == [Answer(7, "gpqa_diamond", True, 812)]

    @pytest.mark.parametrize("content", ['{"summary": {}, "detailed_results": null}', "not json", "[1]"])
    def test_nothing_graded(self, tmp_path, content):
        path = tmp_path / "accuracy.json"
        path.write_text(content)
        assert read_graded_answers(path) == []

    def test_missing_file(self, tmp_path):
        assert read_graded_answers(tmp_path / "accuracy.json") == []

    def test_gpt_oss_evaluation_grades_each_answer(self):
        benchmark = BENCHMARKS["gpt-oss-120b"]
        assert benchmark.graded_answers == "accuracy.json"
        assert "--verbose" in benchmark.evaluation


class TestRunEfficiency:
    def test_uses_the_sampling_window(self):
        power = PowerSummary(timeline=[_sample(10.0, 100.0), _sample(110.0, 100.0)], server_avg_w=500.0)
        total = run_efficiency(ANSWERS, power)[-1]
        assert total.seconds == 100.0
        assert total.gpu_joules == 10000.0
        assert total.server_joules == 50000.0

    def test_without_power(self):
        total = run_efficiency(ANSWERS, None)[-1]
        assert (total.seconds, total.gpu_joules, total.server_joules) == (None, None, None)
        assert total.tokens_per_correct == 500 / 3

    def test_rows_are_measures_with_a_column_per_group(self):
        rows = token_efficiency_rows(run_efficiency(ANSWERS, None))
        assert [row[0] for row in rows] == [measure[0] for measure in MEASURES]
        by_name = {row[0]: row[1:] for row in rows}
        assert by_name["answers"] == ["", "2", "2", "4"]
        assert by_name["accuracy"] == ["%", "50.0", "100.0", "75.0"]
        assert by_name["output tokens / correct answer"] == ["tokens", "400", "50", "167"]
        assert by_name["GPU energy / correct answer"] == ["Wh", "-", "-", "-"]
        assert by_name["output tokens, mean of a correct answer"] == ["tokens", "100", "50", "67"]
        assert by_name["output tokens, mean of a wrong answer"] == ["tokens", "300", "-", "300"]
        assert by_name["share of output tokens on wrong answers"] == ["%", "75.0", "0.0", "60.0"]

    def test_productivity_per_watt_rows(self):
        power = PowerSummary(timeline=[_sample(0.0, 200.0), _sample(100.0, 200.0)], server_avg_w=500.0)
        by_name = {row[0]: row[1:] for row in token_efficiency_rows(run_efficiency(ANSWERS, power))}
        assert by_name["GPU power, mean of the run"][-1] == "200"
        assert by_name["productivity per watt, GPU"] == ["questions/h/W", "0.225", "1.800", "0.540"]
        assert by_name["productivity per watt, server"][-1] == "0.216"
        assert by_name["correct answers' tokens per watt, GPU"] == ["tok/s/W", "0.006", "0.025", "0.010"]
        assert not any("intelligence" in name for name in by_name)


class TestTips:
    POWER = PowerSummary(timeline=[_sample(0.0, 200.0), _sample(100.0, 200.0)], server_avg_w=500.0)

    def tips(self, power=POWER):
        rows = run_efficiency(ANSWERS, power)
        names = [measure.name for measure in MEASURES]
        return {name: tips for name, tips in zip(names, token_efficiency_tips(rows), strict=True)}

    def test_tips_are_shaped_like_the_rows(self):
        rows = run_efficiency(ANSWERS, self.POWER)
        assert [len(row) for row in token_efficiency_tips(rows)] == [len(row) for row in token_efficiency_rows(rows)]

    def test_every_derived_value_shown_has_a_tip(self):
        rows = run_efficiency(ANSWERS, self.POWER)
        counted = {"answers", "correct answers"}
        for values, tips in zip(token_efficiency_rows(rows), token_efficiency_tips(rows), strict=True):
            for value, tip in zip(values[2:], tips[2:], strict=True):
                assert bool(tip) == (value != "-" and values[0] not in counted), (values[0], value, tip)

    def test_tips_show_the_inputs(self):
        tips = self.tips()
        assert tips["accuracy"][-1] == "3 correct ÷ 4 answers"
        assert tips["output tokens, mean of a wrong answer"][-1] == (
            "300 output tokens on wrong answers ÷ 1 wrong answer"
        )
        assert tips["run time / correct answer"][-1] == "100.0 s of the run ÷ 3 correct answers"
        assert tips["productivity per watt, GPU"][-1] == "3 questions ÷ 5.6 Wh GPU energy"
        assert tips["correct answers' tokens per watt, GPU"][-1] == (
            "200 output tokens on correct answers ÷ 20 kJ GPU energy"
        )

    def test_a_group_tip_names_its_share_of_the_run(self):
        assert self.tips()["run time / correct answer"][2] == (
            "80.0 s of the run, its share of the run by output tokens ÷ 1 correct answer"
        )

    def test_no_tip_where_there_is_no_value(self):
        tips = self.tips(power=None)
        assert tips["GPU energy / correct answer"][2:] == ["", "", ""]
        assert tips["output tokens, mean of a wrong answer"][3] == ""


class TestProductivityPerWatt:
    def test_only_correct_answers_count_over_all_of_the_energy(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=7200.0, server_joules=14400.0)
        assert (total.productive_per_gpu_wh, total.productive_per_server_wh) == (1.5, 0.75)
        assert aime.productive_per_gpu_wh == 1 / 1.6
        assert total.correct_tokens_per_gpu_joule == 200 / 7200
        assert gpqa.correct_tokens_per_server_joule == 100 / 2880

    def test_a_wrong_answer_lowers_it(self):
        right = token_efficiency([Answer(0, "a", True, 10)], gpu_joules=100.0)[-1]
        mixed = token_efficiency([Answer(0, "a", True, 10), Answer(1, "a", False, 10)], gpu_joules=200.0)[-1]
        assert mixed.productive_per_gpu_wh == right.productive_per_gpu_wh / 2

    def test_no_correct_answer_is_zero(self):
        [total] = token_efficiency([Answer(0, "a", False, 10)], gpu_joules=100.0)
        assert (total.productive_per_gpu_wh, total.correct_tokens_per_gpu_joule) == (0, 0)

    def test_without_power_there_is_none(self):
        [total] = token_efficiency([Answer(0, "a", True, 10)], seconds=10.0)
        assert (total.productive_per_gpu_wh, total.correct_tokens_per_server_joule) == (None, None)


class TestMinCorrectPct:
    # Question 1 right in 4 of 4 repeats, question 2 in 3 of 4, question 3 in 1 of 4
    ANSWERS = [
        Answer(10 * question + repeat, "aime25", repeat < right, 10, question=question)
        for question, right in ((1, 4), (2, 3), (3, 1))
        for repeat in range(4)
    ]

    @pytest.mark.parametrize(("pct", "counted"), [(100, 3), (90, 3), (75, 4), (60, 5), (50, 5)])
    def test_wrong_questions_may_make_up_the_rest_of_the_count(self, pct, counted):
        wrong = [Answer(100 + question, "aime25", False, 10, question=question) for question in (4, 5)]
        [total] = token_efficiency([*self.ANSWERS, *wrong], gpu_joules=3600.0, min_correct_pct=pct)
        assert (total.questions, total.correct_questions, total.counted_questions) == (5, 3, counted)
        assert total.productive_per_gpu_wh == counted
        assert total.correct_tokens_per_gpu_joule == 80 / 3600

    def test_a_wrong_repeat_does_not_drop_a_question(self):
        [total] = token_efficiency(self.ANSWERS)
        assert (total.correct, total.correct_questions, total.counted_questions) == (8, 3, 3)

    def test_a_question_wrong_in_every_repeat_is_not_counted(self):
        answers = [Answer(i, "a", False, 1, question=1) for i in range(8)]
        for pct in (100, 1):
            assert token_efficiency(answers, min_correct_pct=pct)[-1].counted_questions == 0

    def test_groups_keep_their_questions_apart(self):
        answers = [Answer(0, "a", True, 1, question=1), Answer(1, "b", False, 1, question=1)]
        total = token_efficiency(answers)[-1]
        assert (total.questions, total.correct_questions) == (2, 1)

    @pytest.mark.parametrize("pct", [0, -1, 101, "80", True, None])
    def test_only_a_percentage_is_taken(self, pct):
        with pytest.raises(ValueError, match="min_correct_pct"):
            token_efficiency(self.ANSWERS, min_correct_pct=pct)

    def test_the_report_names_the_percentage_and_says_when_repeats_are_unknown(self):
        reporter = MagicMock()
        report_token_efficiency(reporter, self.ANSWERS, None, 75)
        notes = [call.args[0] for call in reporter.note.call_args_list]
        assert any("At least 75% of the questions in the total" in note for note in notes)
        assert NO_QUESTIONS_NOTE not in notes
        report_token_efficiency(reporter, ANSWERS, None)
        assert reporter.note.call_args.args[0] == NO_QUESTIONS_NOTE


class TestQuestionSetsNote:
    def test_follows_the_table_and_names_each_set(self):
        reporter = MagicMock()
        report_token_efficiency(reporter, [Answer(0, "aime25", True, 1), Answer(1, "other", True, 1)], None)
        assert [call[0] for call in reporter.method_calls[:2]] == ["table", "note"]
        note = reporter.note.call_args_list[0].args[0]
        assert "question sets used in the test" in note
        assert "aime25 (competition maths, graded on the final number); other." in note

    def test_left_out_with_one_question_set(self):
        reporter = MagicMock()
        report_token_efficiency(reporter, [Answer(0, "aime25", True, 1)], None)
        assert not any("question sets" in call.args[0] for call in reporter.note.call_args_list)


class TestRetries:
    # Question 1 right at once, 2 on its second repeat, 3 on its second time asked again, 4 never
    ANSWERS = [
        Answer(0, "aime25", True, 10, question=1),
        Answer(1, "aime25", True, 10, question=1),
        Answer(2, "aime25", False, 10, question=2),
        Answer(3, "aime25", True, 10, question=2),
        Answer(4, "aime25", False, 10, question=3),
        Answer(5, "aime25", False, 10, question=3),
        Answer(6, "aime25", False, 10, question=4),
        Answer(7, "aime25", False, 10, question=4),
        Answer(5, "aime25", False, 10, question=3, retry=True),
        Answer(4, "aime25", True, 10, question=3, retry=True),
        *(Answer(6, "aime25", False, 10, question=4, retry=True) for _ in range(4)),
    ]

    def test_counts_the_tries_before_the_first_correct_one(self):
        [total] = token_efficiency(self.ANSWERS, max_retries=5)
        assert [(q.name, q.retries, q.correct) for q in total.tries] == [
            ("aime25 #1", 0, True),
            ("aime25 #2", 1, True),
            ("aime25 #3", 3, True),
            ("aime25 #4", 5, False),
        ]
        assert (total.correct_questions, total.counted_questions, total.retried_answers) == (3, 3, 6)

    def test_a_question_keeps_its_name_whatever_order_answers_finish_in(self):
        answers = [Answer(q, "a", q != 7, 1, question=q) for q in (9, 7, 3)]
        for order in (answers, answers[::-1]):
            [total] = token_efficiency(order)
            assert [(q.name, q.correct) for q in total.tries] == [("a #1", True), ("a #2", False), ("a #3", True)]

    def test_an_answer_past_the_limit_does_not_count(self):
        [total] = token_efficiency(self.ANSWERS, max_retries=2)
        assert [(q.retries, q.correct) for q in total.tries] == [(0, True), (1, True), (2, False), (2, False)]
        assert token_efficiency(self.ANSWERS, max_retries=0)[-1].correct_questions == 1

    def test_accuracy_leaves_retries_out_and_energy_does_not(self):
        [total] = token_efficiency(self.ANSWERS, gpu_joules=3600.0)
        assert (total.accuracy, total.answers, total.tokens) == (3 / 8, 14, 140)
        assert total.productive_per_gpu_wh == 3

    def test_hover_lists_each_questions_retries(self):
        rows = run_efficiency(self.ANSWERS, None, max_retries=5)
        tips = {m.name: tip[-1] for m, tip in zip(MEASURES, token_efficiency_tips(rows), strict=True)}
        assert tips["questions answered correctly"].splitlines() == [
            "of 4 questions asked, answered correctly after:",
            "1 on the first try: 0/5 retries",
            "aime25 #2: 1/5 retries",
            "aime25 #3: 3/5 retries",
        ]
        assert tips["questions aborted"].splitlines() == [
            "of 4 questions asked, not answered correctly after:",
            "aime25 #4: 5/5 retries",
        ]

    def test_aborted_questions_leave_the_total_but_their_energy_stays(self):
        power = PowerSummary(timeline=[_sample(0.0, 140.0), _sample(3600.0, 140.0)], server_avg_w=280.0)
        rows = run_efficiency(self.ANSWERS, power, max_retries=5)
        shown = {row[0]: row[-1] for row in token_efficiency_rows(rows)}
        tips = {m.name: tip[-1] for m, tip in zip(MEASURES, token_efficiency_tips(rows), strict=True)}
        assert (shown["questions"], shown["questions answered correctly"], shown["questions aborted"]) == (
            "3",
            "3",
            "1",
        )
        assert tips["questions"] == "4 questions asked, 1 left out: those aborted"
        assert shown["productivity per watt, GPU"] == "0.021"
        assert shown["productivity per watt, GPU, without aborted questions' energy"] == "0.037"
        assert shown["productivity per watt, server, without aborted questions' energy"] == "0.019"
        assert tips["productivity per watt, GPU, without aborted questions' energy"] == (
            "3 questions ÷ 80.0 Wh GPU energy, 60.0 Wh of 1 aborted question left out by output tokens"
        )

    def test_a_lower_percentage_keeps_aborted_questions_in_the_total(self):
        rows = run_efficiency(self.ANSWERS, None, min_correct_pct=75, max_retries=5)
        assert {row[0]: row[-1] for row in token_efficiency_rows(rows)}["questions"] == "4"
        tips = {m.name: tip[-1] for m, tip in zip(MEASURES, token_efficiency_tips(rows), strict=True)}
        assert tips["questions"] == (
            "4 questions asked, 0 left out; 1 aborted kept, at least 75% being answered correctly"
        )

    def test_only_aborted_questions_leave_no_energy_to_divide_by(self):
        [total] = token_efficiency([Answer(0, "a", False, 10)], gpu_joules=100.0)
        assert (total.productive_per_gpu_wh, total.solved_per_gpu_wh) == (0, None)

    def test_nothing_aborted_gives_both_lines_the_same_value(self):
        [total] = token_efficiency([Answer(0, "a", True, 10)], gpu_joules=100.0)
        assert total.solved_per_gpu_wh == total.productive_per_gpu_wh

    def test_a_long_hover_is_cut_short(self):
        answers = [Answer(2 * q + r, "a", r == 1, 1, question=q) for q in range(50) for r in (0, 1)]
        tips = {
            m.name: tip[-1]
            for m, tip in zip(MEASURES, token_efficiency_tips(run_efficiency(answers, None)), strict=True)
        }
        assert tips["questions answered correctly"].endswith("and 10 more, in retries.json")

    @pytest.mark.parametrize("limit", [-1, 2.5, "20", True, None])
    def test_only_a_whole_number_is_a_limit(self, limit):
        with pytest.raises(ValueError, match="max_retries"):
            token_efficiency(self.ANSWERS, max_retries=limit)
