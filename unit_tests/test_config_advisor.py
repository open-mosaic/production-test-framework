# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

import functools
import itertools
from dataclasses import replace

import pytest

from production_test_framework.agentx.server_metrics import WorkerKvStats
from production_test_framework.vllm import config_advisor
from production_test_framework.vllm.config_advisor import (
    DECODE_KV_FACTOR,
    PUSH_SLOWDOWN,
    Cluster,
    Forecast,
    Layout,
    Network,
    PrefillForecast,
    Replay,
    SessionCall,
    Speeds,
    Targets,
    advise,
    assumed_speeds,
    calibrate,
    forecast_decode,
    forecast_prefill,
    kv_pool_tokens,
    rank_layouts,
    rank_session_layouts,
    rate_requests,
    session_calls,
    session_requests,
)
from production_test_framework.vllm.model_fit import GIB, ModelFootprint


def _requests(count=10, every_ms=1000, tokens=1000, output=10):
    """Prompts that share no block, so no cache helps."""
    return [
        {"timestamp": n * every_ms, "input_length": tokens, "output_length": output, "hash_ids": [n]}
        for n in range(count)
    ]


#: Prefill at 500 tokens a second a GPU: a 1000-token prompt takes 2 s on one, 1 s on two
SPEEDS = Speeds(prefill_tokens_per_s={1: 500}, inter_token_s={1: 0.01}, decode_kv_factor=1.0)
# As calibrated on a run, whose prefill speed already counts its KV cache pushes
CALIBRATED = replace(SPEEDS, pushes_counted=frozenset({1}))
POOLS = {1: 100_000, 2: 100_000}


class TestPoolAndAssumedSpeeds:
    MODEL = ModelFootprint(
        "org/tiny",
        0,
        0,
        8 * GIB,
        {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "num_hidden_layers": 2},
    )

    def test_the_pool_is_what_weights_and_overhead_leave_over_a_tokens_kv_cache(self):
        sizes = {"gpu_bytes": 16 * GIB, "memory_utilization": 0.5, "overhead_bytes": 0}
        # Half of 16 GiB, less 4 GiB of weights, over 2 layers x 1 KV head x 64 x keys and values x 2 bytes
        assert kv_pool_tokens(self.MODEL, tensor_parallel=2, **sizes) == 4 * GIB // 512
        assert kv_pool_tokens(self.MODEL, tensor_parallel=1, **sizes) == 0

    def test_assumed_speeds_come_from_flops_and_bandwidth(self):
        speeds = assumed_speeds(parameters=1e9, weight_bytes=2e9, gpu_flops=1e12, gpu_bytes_per_s=1e12, efficiency=0.5)
        assert speeds.prefill_at(1) == pytest.approx(250)
        assert speeds.inter_token_at(1) == pytest.approx(0.004)
        assert not speeds.measured


class TestSpeeds:
    #: Measured at TP 2 and 8: a TP 8 worker is only twice as fast as a TP 2 one
    SPEEDS = Speeds({2: 1000, 8: 2000}, {2: 0.04, 8: 0.03})

    def test_a_measured_size_is_used_as_is(self):
        assert (self.SPEEDS.prefill_at(8), self.SPEEDS.inter_token_at(8)) == (2000, 0.03)

    def test_below_the_smallest_size_measured_speed_shrinks_with_the_gpus(self):
        assert (self.SPEEDS.prefill_at(1), self.SPEEDS.inter_token_at(1)) == (500, pytest.approx(0.08))

    def test_between_two_sizes_measured_speed_is_interpolated_on_a_log_scale(self):
        # Halfway from TP 2 to TP 8: the geometric mean of their speeds
        assert self.SPEEDS.prefill_at(4) == pytest.approx(2000**0.5 * 1000**0.5)
        assert self.SPEEDS.inter_token_at(4) == pytest.approx((0.04 * 0.03) ** 0.5)

    def test_above_the_largest_size_measured_more_gpus_do_not_help(self):
        assert (self.SPEEDS.prefill_at(16), self.SPEEDS.inter_token_at(16)) == (2000, 0.03)

    def test_assumed_speeds_grow_with_the_gpus(self):
        assumed = Speeds({1: 500}, {1: 0.04}, measured=False)
        assert (assumed.prefill_at(4), assumed.inter_token_at(4)) == (2000, 0.01)

    def test_the_kv_factor_is_the_default_until_measured(self):
        assert (Speeds({1: 1}, {1: 1}).kv_factor, Speeds({1: 1}, {1: 1}, 1.1).kv_factor) == (DECODE_KV_FACTOR, 1.1)

    def test_combined_runs_average_each_size_and_keep_the_largest_kv_factor_measured(self):
        runs = [Speeds({4: 100}, {4: 0.02}, 1.1), Speeds({4: 300}, {8: 0.05}, 1.2), Speeds({8: 500}, {})]
        assert Speeds.combined(runs) == Speeds({4: 200, 8: 500}, {4: 0.02, 8: 0.05}, 1.2)
        assert Speeds.combined(runs[2:]).decode_kv_factor is None


class TestDecodeByLoad:
    SPEEDS = Speeds({4: 1000}, {4: 0.02}, decode_by_load={4: {1: 0.02, 4: 0.03, 16: 0.06}})

    def test_on_the_curve_between_its_points(self):
        at = self.SPEEDS.inter_token_by_load(4)
        assert at(4) == 0.03
        assert at(10) == pytest.approx(0.045)

    def test_below_its_first_point_and_past_its_last(self):
        at = self.SPEEDS.inter_token_by_load(4)
        assert at(0.5) == 0.02
        # On through the last two points
        assert at(28) == pytest.approx(0.09)

    def test_a_size_without_a_curve_takes_its_inter_token_time(self):
        assert self.SPEEDS.inter_token_by_load(8)(64) == self.SPEEDS.inter_token_at(8)

    def test_combined_keeps_the_curves(self):
        combined = Speeds.combined([self.SPEEDS, Speeds({8: 1500}, {8: 0.03})])
        assert combined.decode_by_load == {4: self.SPEEDS.decode_by_load[4]}

    def test_overlaid_speeds_win_at_their_sizes_and_hide_the_curves_there(self):
        probed = Speeds(
            {4: 3000.0, 8: 4000.0}, {4: 0.02, 8: 0.03}, decode_by_load={4: {1: 0.02, 16: 0.05}, 8: {1: 0.03, 16: 0.06}}
        )
        merged = probed.overlaid(Speeds({4: 5000.0}, {4: 0.025}, 1.2))
        assert merged.prefill_tokens_per_s == {4: 5000.0, 8: 4000.0}
        assert merged.inter_token_s == {4: 0.025, 8: 0.03}
        # The run's decode speed at TP 4, not the probe's curve
        assert (merged.decode_kv_factor, merged.decode_by_load) == (1.2, {8: {1: 0.03, 16: 0.06}})


class TestPushSlowdown:
    PROBED = Speeds({2: 3000.0, 8: 4000.0}, {2: 0.03, 8: 0.02})

    def test_speeds_not_calibrated_on_a_run_slow_while_pushing(self):
        assert self.PROBED.push_slowdown_at(8) == PUSH_SLOWDOWN
        # Between sizes not calibrated, too
        assert self.PROBED.push_slowdown_at(4) == PUSH_SLOWDOWN
        assert Speeds({8: 4000.0}, {8: 0.02}, pushes_counted=frozenset({8})).push_slowdown_at(8) == 0

    def test_a_run_s_speed_already_counts_its_pushes(self):
        merged = self.PROBED.overlaid(Speeds({2: 2500.0}, {2: 0.03}, pushes_counted=frozenset({2})))
        assert merged.pushes_counted == {2}
        assert (merged.push_slowdown_at(2), merged.push_slowdown_at(8)) == (0, PUSH_SLOWDOWN)
        # A size between one calibrated on a run and one not is slowed
        assert merged.push_slowdown_at(4) == PUSH_SLOWDOWN
        # Past the largest size, the speed and the slowdown are the nearest size's
        assert (merged.prefill_at(16), merged.push_slowdown_at(16)) == (4000.0, PUSH_SLOWDOWN)

    def test_combined_a_size_counts_its_pushes_if_every_measure_of_it_did(self):
        run = Speeds({2: 2500.0, 4: 3500.0}, {2: 0.03}, pushes_counted=frozenset({2, 4}))
        assert Speeds.combined([self.PROBED, run]).pushes_counted == {4}


class TestForecastPrefill:
    @pytest.mark.parametrize(
        "workers, slow_down, queue, done, busy",
        [
            (1, 1, [0, 1], [2, 4], 4.0),  # one worker queues the requests first in, first out
            (2, 1, [0, 0], [2, 3], 2.0),  # workers take turns
            (1, 2, [0, 0], [2, 4], 2.0),  # a slower replay spreads the requests
        ],
    )
    def test_requests_queue_for_the_workers(self, workers, slow_down, queue, done, busy):
        replay = Replay(_requests(2, tokens=2000))
        forecast = forecast_prefill(replay, workers=workers, tokens_per_s=1000, cache_tokens=0, slow_down=slow_down)
        assert (list(forecast.queue_s), list(forecast.done_s), forecast.busy) == (queue, done, busy)

    def test_the_prefix_cache_leaves_only_the_last_token_to_compute(self):
        same = [{**request, "hash_ids": [0, 1], "input_length": 1025} for request in _requests(2)]
        forecast = forecast_prefill(Replay(same), workers=1, tokens_per_s=1025, cache_tokens=4096)
        assert (forecast.prompt_tokens, forecast.computed_tokens, list(forecast.done_s)) == (
            2050,
            1026,
            [1, 1 + 1 / 1025],
        )

    def test_requests_arriving_at_once_are_busy_without_end(self):
        assert forecast_prefill(
            Replay(_requests(2, every_ms=0)), workers=1, tokens_per_s=1000, cache_tokens=0
        ).busy == float("inf")


class TestForecastDecode:
    PREFILL = forecast_prefill(
        Replay(_requests(2, every_ms=0, tokens=990)), workers=2, tokens_per_s=990, cache_tokens=0
    )

    def test_requests_hold_their_tokens_until_their_last(self):
        forecast = forecast_decode(Replay(_requests(2)), self.PREFILL, workers=1, inter_token_s=0.1, pool_tokens=4000)
        assert forecast == pytest.approx(2 * 1010 / 4000)

    def test_workers_take_turns_and_the_factor_scales_the_peak(self):
        forecast = forecast_decode(
            Replay(_requests(2)), self.PREFILL, workers=2, inter_token_s=0.1, pool_tokens=4000, kv_factor=1.5
        )
        assert forecast == pytest.approx(1.5 * 1010 / 4000)

    def test_a_slower_token_under_load_holds_requests_longer(self):
        # Two requests leave prefill at 0 s and one at 1.5 s; each writes 10 tokens
        replay = Replay(_requests(3))
        prefill = PrefillForecast(3000, 3000, [0, 0, 0], 0.1, [0.0, 0.0, 1.5])
        fixed = forecast_decode(replay, prefill, workers=1, inter_token_s=0.1, pool_tokens=10_000)
        # At 0.1 s a token the first two are done by 1 s; at two held the time grows, and they overlap the third
        loaded = forecast_decode(
            replay, prefill, workers=1, inter_token_s=lambda held: 0.1 + 0.2 * (held - 1), pool_tokens=10_000
        )
        assert fixed == pytest.approx(2 * 1010 / 10_000)
        assert loaded == pytest.approx(3 * 1010 / 10_000)

    def test_requests_go_round_robin_in_the_order_they_arrive(self):
        # The third leaves prefill before the second: it still goes to the first worker, beside the first
        replay = Replay(_requests(3, output=3))
        prefill = PrefillForecast(3000, 3000, [0, 0, 0], 0.1, [0.0, 0.5, 0.1])
        held = forecast_decode(replay, prefill, workers=2, inter_token_s=0.1, pool_tokens=10_000)
        assert held == pytest.approx(2 * 1003 / 10_000)

    def test_each_step_takes_the_time_at_the_requests_held_then(self):
        # One request alone writes at 0.1 s a token; a second, from 0.5 s, slows both to 0.4 s
        replay = Replay(_requests(2))
        prefill = PrefillForecast(2000, 2000, [0, 0], 0.1, [0.0, 0.5])
        at = {1: 0.1, 2: 0.4}
        # By 0.5 s the first has written 5 tokens; its last 5 take 2 s: it holds its tokens until 2.5 s
        assert forecast_decode(
            replay, prefill, workers=1, inter_token_s=at.__getitem__, pool_tokens=10_000
        ) == pytest.approx(0.202)
        # Arriving at 1.0 s it finds the first done, and the peak is one request's
        prefill = PrefillForecast(2000, 2000, [0, 0], 0.1, [0.0, 1.0])
        assert forecast_decode(
            replay, prefill, workers=1, inter_token_s=at.__getitem__, pool_tokens=10_000
        ) == pytest.approx(0.101)

    def test_the_kv_cache_push_delays_decode(self):
        # Prefill at once; each request decodes for 1 s, the second arriving just after the first ends
        replay = Replay(_requests(2, every_ms=1100))
        # Decode calibrated on a run: not slowed further
        speeds = Speeds({1: 1e12}, {1: 0.1}, 1.0, decode_counted=frozenset({1}))
        layout = Layout(1, 1, 1, 1)

        def keeps_up(network, link_s=0.0):
            forecast = config_advisor._forecast_within(
                replay, layout, {1: 1300}, speeds, Targets(), 1.0, network=network, link_s=link_s
            )
            return forecast is not None

        assert keeps_up(None)
        # The first's KV cache takes 0.5 s to reach decode: the second takes room beside it on arrival
        assert not keeps_up(Network(1e12, 1, {(1, 1): {1: 0.5 / 1000}}))
        # The link may be busy 80% of the 1.1 s the requests arrive over
        assert not keeps_up(None, link_s=0.9)

    def test_decode_timed_alone_is_slowed_unless_calibrated_on_a_run(self):
        # Two requests 1.1 s apart, each writing 10 tokens: 1 s at 0.1 s a token, 1.3 s slowed
        replay = Replay(_requests(2, every_ms=1100))
        prefill = PrefillForecast(2000, 2000, [0.0, 0.0], 0.1, [0.0, 1.1])
        alone = Speeds({1: 1e12}, {1: 0.1}, 1.0)
        calibrated = replace(alone, decode_counted=frozenset({1}))
        assert alone.decode_slowdown_at(1) == config_advisor.DECODE_SLOWDOWN == 1.3
        assert calibrated.decode_slowdown_at(1) == 1.0
        kv = functools.partial(config_advisor._decode_kv, replay, prefill, 1, 1, {1: 4000}, slow_down=1.0)
        # Calibrated, one request at a time; slowed, the first still writes when the second arrives
        assert kv(speeds=calibrated) == pytest.approx(1010 / 4000)
        assert kv(speeds=alone) == pytest.approx(2020 / 4000)

    def test_decode_takes_room_for_a_prompt_when_it_arrives(self):
        # The second arrives at 0.5 s, while the first writes, but leaves prefill only at 2 s
        replay = Replay(_requests(2, every_ms=500))
        prefill = PrefillForecast(2000, 2000, [0, 0], 0.1, [0.0, 2.0])
        decode = functools.partial(forecast_decode, replay, prefill, workers=1, inter_token_s=0.1, pool_tokens=10_000)
        assert decode() == pytest.approx(0.101)
        assert decode(reserved_s=[0.0, 0.5]) == pytest.approx(0.201)


class TestPushes:
    def test_a_push_slows_with_those_in_flight_to_its_worker(self):
        # A second of a 1000-token push alone, two at once
        pushes = config_advisor._Pushes(2, [1000] * 5, {1: 1e-3, 2: 2e-3}.__getitem__, 1, compute_slowdown=0.0)
        assert pushes.end(0, 0.0, 0.0) == pytest.approx(1.0)
        # Request 1 goes to the other worker; request 2 to the first, still pushing
        assert pushes.end(1, 0.5, 0.0) == pytest.approx(1.5)
        assert pushes.end(2, 0.5, 0.0) == pytest.approx(2.5)
        # Pushes that ended are forgotten
        assert pushes.end(4, 3.0, 3.0) == pytest.approx(4.0)

    def test_prefill_waits_for_pushes_to_free_its_pool(self):
        # Two 1000-token prompts at once on one worker of 1500 tokens: the second waits for the
        # first's push, 1 s after its 0.1 s of prefill
        replay = Replay(_requests(2, every_ms=0))
        pushes = config_advisor._Pushes(1, [1000, 1000], lambda _flying: 1e-3, 1, compute_slowdown=0.0)
        forecast = forecast_prefill(replay, workers=1, tokens_per_s=10_000, cache_tokens=1500, pushes=pushes)
        assert forecast.queue_s == pytest.approx([0.0, 1.1])
        assert forecast.done_s == pytest.approx([1.1, 2.2])

    def test_a_prompt_computes_slower_for_each_push_in_flight_from_its_worker(self):
        # Three 1000-token prompts 0.5 s apart on one worker at 10,000 tokens a second: 0.1 s each
        # alone; each push takes 1 s, so the second starts with one push in flight, the third with two
        replay = Replay(_requests(3, every_ms=500))
        pushes = config_advisor._Pushes(1, [1000] * 3, lambda _flying: 1e-3, 1, compute_slowdown=0.1)
        forecast = forecast_prefill(replay, workers=1, tokens_per_s=10_000, cache_tokens=10_000, pushes=pushes)
        assert forecast.done_s == pytest.approx([1.1, 1.61, 2.12])
        assert forecast.busy == pytest.approx((0.1 + 0.11 + 0.12) / 1.0)

    def test_the_pushes_slow_a_prompt_down_at_most_so_much(self):
        # As above, 50% slower a push in flight, but at most MAX_PUSH_SLOWDOWN times
        replay = Replay(_requests(3, every_ms=500))
        pushes = config_advisor._Pushes(1, [1000] * 3, lambda _flying: 1e-3, 1, compute_slowdown=0.5)
        forecast = forecast_prefill(replay, workers=1, tokens_per_s=10_000, cache_tokens=10_000, pushes=pushes)
        assert config_advisor.MAX_PUSH_SLOWDOWN == 1.3
        assert forecast.done_s == pytest.approx([1.1, 1.63, 2.13])

    def test_the_push_curve_for_the_pair_else_the_decode_size_else_the_link(self):
        network = Network(100.0, 1, {(2, 8): {1: 1.0, 4: 2.0}, (4, 4): {1: 3.0}})
        assert network.push_s_per_byte(2, 8)(4) == 2.0
        assert network.push_s_per_byte(4, 8)(1) == 1.0
        assert network.push_s_per_byte(2, 2)(3) == pytest.approx(0.03)


class TestAdvise:
    def test_the_fewest_gpus_that_keep_prefill_under_80_percent_busy(self):
        # 20 s of prefill on one GPU over 9 s of arrivals: 4 GPUs at one a worker, or 2 workers of 2
        advice = advise(Replay(_requests()), cluster=Cluster(1, 8), pool_tokens=POOLS, speeds=SPEEDS)
        assert advice.layout == Layout(prefill_tp=1, prefill_workers=4, decode_tp=1, decode_workers=1)
        assert (advice.slow_down, advice.prefill.busy, advice.notes) == (1.0, pytest.approx(6 / 9), ())

    def test_too_few_gpus_need_a_slower_replay(self):
        advice = advise(Replay(_requests()), cluster=Cluster(1, 2), pool_tokens=POOLS, speeds=SPEEDS)
        assert advice.layout == Layout(1, 1, 1, 1)
        assert advice.slow_down == pytest.approx(20 / 9 / 0.8, rel=0.01)
        assert advice.notes == (
            f"The cluster keeps up only with the trace replayed {advice.slow_down:.2f} times slower.",
        )

    def test_a_queue_target_asks_for_more_workers(self):
        # Three prompts at once, then one 10 s later: one worker is 80% busy, but they wait 1.5 s on average
        requests = [{**r, "timestamp": 0} for r in _requests(3)] + [{**_requests(1)[0], "timestamp": 10_000}]
        relaxed, queued = (
            advise(Replay(requests), cluster=Cluster(1, 8), pool_tokens=POOLS, speeds=SPEEDS, targets=targets)
            for targets in (Targets(), Targets(max_prefill_queue_s=0.5))
        )
        assert (relaxed.layout.prefill_workers, relaxed.prefill.queue_mean_s) == (1, 1.5)
        assert (queued.layout.prefill_workers, queued.prefill.queue_mean_s) == (2, 0.5)

    def test_decode_needs_room_for_the_requests_it_holds(self):
        # Each holds 2000 tokens for 10 s: all 10 at once on one decode worker, 5 on each of two
        advice = advise(Replay(_requests(output=1000)), cluster=Cluster(1, 8), pool_tokens={1: 20_000}, speeds=SPEEDS)
        assert (advice.layout.decode_workers, advice.decode_kv_peak) == (2, 0.5)

    def test_a_worker_takes_gpus_of_one_host(self):
        # Six GPUs, but one 2-GPU worker a 3-GPU host: one prefill worker, 10 s of prefill over 9 s
        speeds = Speeds({2: 1000}, {2: 0.005}, 1.0)
        advice = advise(Replay(_requests()), cluster=Cluster(2, 3), pool_tokens={2: 100_000}, speeds=speeds)
        assert advice.layout == Layout(2, 1, 2, 1)
        assert advice.slow_down == pytest.approx(10 / 9 / 0.8, rel=0.01)

    def test_no_layout_when_no_pool_holds_the_longest_request(self):
        advice = advise(Replay(_requests()), cluster=Cluster(1, 8), pool_tokens={1: 1000}, speeds=SPEEDS)
        assert (advice.layout, advice.notes) == (None, ("No layout keeps up even with the trace 100 times slower.",))

    def test_notes_say_when_speeds_are_assumed_or_extrapolated(self):
        assumed = advise(
            Replay(_requests()), cluster=Cluster(1, 8), pool_tokens=POOLS, speeds=replace(SPEEDS, measured=False)
        )
        measured_at_2 = advise(
            Replay(_requests()), cluster=Cluster(1, 8), pool_tokens=POOLS, speeds=Speeds({2: 1000}, {2: 0.005})
        )
        assert assumed.notes == ("Speeds and decode's KV cache factor assumed, not measured: calibrate them on a run.",)
        assert measured_at_2.notes == (
            "Speeds not measured at prefill TP 1 and decode TP 1: extrapolated from other sizes.",
        )


class TestCalibrate:
    #: 10 prompts of 1000 tokens a second apart, prefilled at 800 tokens a second: each waits 0.25 s more.
    #: Batched, each took 2 s to compute: 500 tokens a second.
    PREFILL = WorkerKvStats(
        "node:8100",
        computed_tokens=10_000,
        timed_requests=10,
        queue_seconds=11.25,
        prefill_seconds=20.0,
        cache_tokens=0,
    )
    DECODE = WorkerKvStats(
        "node:8200", decoded_tokens=100, inter_token_seconds=1.0, usage_max_pct=20.0, pool_tokens=10_100
    )

    def test_the_prefill_speed_matches_the_queue_of_a_busy_run(self):
        calibration = calibrate(Replay(_requests()), [self.PREFILL], [self.DECODE], prefill_tp=2, decode_tp=1)
        assert calibration.from_queue
        assert calibration.speeds.prefill_tokens_per_s == {2: pytest.approx(800, rel=1e-6)}
        assert calibration.queue_mean_s == pytest.approx(calibration.measured_queue_mean_s) == pytest.approx(1.125)
        assert (calibration.computed_tokens, calibration.measured_computed_tokens) == (10_000, 10_000)

    def test_decode_gives_the_inter_token_time_and_the_kv_factor(self):
        # Prompts 3 s apart, 2 s of work each at the 500 tokens a second computing took: prefill keeps up
        calibration = calibrate(
            Replay(_requests(every_ms=3000)), [self.PREFILL], [self.DECODE], prefill_tp=1, decode_tp=4
        )
        # Requests do not overlap on decode: each holds 1010 of 10,100 tokens, and the run saw 20%
        assert (calibration.decode_kv_peak, calibration.measured_decode_kv_peak) == (pytest.approx(0.1), 0.2)
        assert calibration.speeds == Speeds(
            {1: 500}, {4: 0.01}, pytest.approx(2.0), pushes_counted=frozenset({1}), decode_counted=frozenset({4})
        )

    def test_an_overloaded_prefill_measures_no_kv_factor(self):
        calibration = calibrate(Replay(_requests()), [self.PREFILL], [self.DECODE], prefill_tp=1, decode_tp=1)
        assert (calibration.speeds.decode_kv_factor, calibration.speeds.inter_token_s) == (None, {1: 0.01})

    @pytest.mark.parametrize("full", [{"usage_max_pct": 100.0}, {"preemptions": 1}, {"usage_max_pct": None}])
    def test_a_full_or_unmeasured_decode_cache_measures_its_speed_but_not_the_kv_factor(self, full):
        decode = replace(self.DECODE, **full)
        calibration = calibrate(Replay(_requests(every_ms=3000)), [self.PREFILL], [decode], prefill_tp=1, decode_tp=1)
        assert (calibration.speeds.decode_kv_factor, calibration.speeds.inter_token_s) == (None, {1: 0.01})

    def test_a_run_that_never_queued_gives_the_slowest_speed_that_does_not(self):
        # A prompt a second, so 1000 tokens a second, not the 500 computing took
        idle = replace(self.PREFILL, queue_seconds=0.0)
        calibration = calibrate(Replay(_requests()), [idle], [self.DECODE], prefill_tp=1, decode_tp=1)
        assert calibration.from_queue
        assert calibration.speeds.prefill_at(1) == pytest.approx(1000, rel=1e-6)

    def test_a_queue_the_arrivals_cannot_explain_gives_the_compute_speed(self):
        stalled = replace(self.PREFILL, queue_seconds=1000.0)
        calibration = calibrate(Replay(_requests()), [stalled], [self.DECODE], prefill_tp=1, decode_tp=1)
        assert (calibration.from_queue, calibration.speeds.prefill_at(1)) == (False, 500)

    def test_the_requests_may_come_in_any_order(self):
        calibrations = (
            calibrate(Replay(r), [self.PREFILL], [self.DECODE], prefill_tp=1, decode_tp=1)
            for r in (_requests(), _requests()[::-1])
        )
        assert next(calibrations) == next(calibrations)

    @pytest.mark.parametrize(
        "prefill, decode",
        [
            (PREFILL, None),
            (replace(PREFILL, cache_tokens=None), DECODE),
            (replace(PREFILL, computed_tokens=0), DECODE),
            (PREFILL, replace(DECODE, pool_tokens=None)),
        ],
    )
    def test_needs_the_workers_timings_and_caches(self, prefill, decode):
        with pytest.raises(ValueError, match="timings and caches"):
            calibrate(Replay(_requests()), [prefill], [decode] if decode else [], prefill_tp=1, decode_tp=1)


class TestRankLayouts:
    # 40 prompts of 1000 tokens over 39 s: 80 s of work for one TP=1 worker, which may be 80% busy
    REPLAY = Replay(_requests(count=40))

    def test_whole_hosts_go_to_prefill_or_decode_best_per_gpu_first(self):
        options = rank_layouts(self.REPLAY, cluster=Cluster(3, 2), pool_tokens=POOLS, speeds=SPEEDS, limit=10)
        best = options[0]
        # Two prefill hosts of two workers each have 20 s of work: 39 x 0.8 / 20 = 1.56 times the trace's speed
        assert (best.prefill_hosts, best.decode_hosts) == (2, 1) and best.layout.prefill_gpus == 4
        assert best.capacity == pytest.approx(39 * 0.8 / 20, rel=0.01)
        assert best.capacity_per_gpu == pytest.approx(best.capacity / 6)
        # At its capacity the busiest prefill worker is at its target, which is what limits it
        assert best.forecast.prefill_busy == pytest.approx(0.8, rel=0.02)
        assert best.limits == "prefill" and best.forecast.link_busy == 0
        per_gpu = [option.capacity_per_gpu for option in options]
        assert per_gpu == sorted(per_gpu, reverse=True)
        assert {(o.prefill_hosts, o.decode_hosts) for o in options} == {(2, 1), (1, 1), (1, 2)}

    def test_a_single_host_splits_its_gpus(self):
        options = rank_layouts(self.REPLAY, cluster=Cluster(1, 4), pool_tokens=POOLS, speeds=SPEEDS)
        # Three prefill workers: the busiest has 14 prompts, 28 s of work
        assert options[0].layout == Layout(1, 3, 1, 1)
        assert options[0].capacity == pytest.approx(39 * 0.8 / 28, rel=0.01)
        assert all(option.layout.gpus <= 4 for option in options)

    def test_a_layout_that_never_keeps_up_is_left_out(self):
        # A request's 1010 tokens fill a TP=1 decode pool past 80% even alone
        pools = {1: 1100, 2: 5000}
        options = rank_layouts(self.REPLAY, cluster=Cluster(2, 2), pool_tokens=pools, speeds=SPEEDS)
        assert {option.layout for option in options} == {Layout(1, 2, 2, 1), Layout(2, 1, 2, 1)}

    def test_the_kv_cache_link_bounds_the_capacity_across_hosts(self):
        # Each 1000-token prompt takes 1 s to send: 40 s over 39, so a single decode host's link binds
        network = Network(bytes_per_s=1000, kv_bytes_per_token=1)
        options = rank_layouts(
            self.REPLAY, cluster=Cluster(3, 2), pool_tokens=POOLS, speeds=CALIBRATED, network=network
        )
        by_hosts = {(o.prefill_hosts, o.decode_hosts): o.capacity for o in options}
        assert by_hosts[(2, 1)] == pytest.approx(39 * 0.8 / 40, rel=0.01)
        assert by_hosts[(1, 2)] == pytest.approx(39 * 0.8 / 40, rel=0.01)
        bound = next(o for o in options if (o.prefill_hosts, o.decode_hosts) == (2, 1))
        assert bound.limits == "link" and bound.forecast.link_busy == pytest.approx(0.8, rel=0.02)

    def test_prefill_slows_while_it_pushes_unless_calibrated_on_a_run(self):
        # Each 1000-token prompt takes 1 s to push, and 2 s to compute: one host's two prefill
        # workers start a prompt while their last push flies, so each takes PUSH_SLOWDOWN longer
        network = Network(bytes_per_s=1000, kv_bytes_per_token=1)

        def capacity(speeds):
            options = rank_layouts(
                self.REPLAY, cluster=Cluster(2, 2), pool_tokens=POOLS, speeds=speeds, network=network
            )
            return next(o.capacity for o in options if o.layout == Layout(1, 2, 1, 2))

        assert capacity(SPEEDS) < capacity(CALIBRATED)

    def test_a_single_host_moves_no_kv_cache_over_the_link(self):
        network = Network(bytes_per_s=1, kv_bytes_per_token=1)
        alone = rank_layouts(self.REPLAY, cluster=Cluster(1, 4), pool_tokens=POOLS, speeds=SPEEDS)
        assert (
            rank_layouts(self.REPLAY, cluster=Cluster(1, 4), pool_tokens=POOLS, speeds=SPEEDS, network=network) == alone
        )

    def test_the_limit(self):
        assert len(rank_layouts(self.REPLAY, cluster=Cluster(4, 2), pool_tokens=POOLS, speeds=SPEEDS, limit=2)) == 2


class TestForecastLimit:
    def test_the_share_closest_to_its_target_limits(self):
        forecast = Forecast(prefill_busy=0.4, prefill_queue_s=1.0, decode_kv=0.7, link_busy=0.5)
        assert forecast.limit(Targets()) == "decode KV cache"
        assert forecast.limit(Targets(max_decode_kv=0.9, max_link_busy=0.6)) == "link"

    def test_a_queue_target_counts_for_prefill(self):
        forecast = Forecast(prefill_busy=0.4, prefill_queue_s=2.0, decode_kv=0.7)
        assert forecast.limit(Targets(max_prefill_queue_s=2.0)) == "prefill"


class TestRateRequests:
    def test_evenly_spaced_at_the_rate(self):
        requests = rate_requests(2, 3, 1000, 50)
        assert [r["timestamp"] for r in requests] == [0, 500, 1000]
        assert all(r["input_length"] == 1000 and r["output_length"] == 50 for r in requests)
        assert not any("hash_ids" in r for r in requests)

    def test_poisson_arrivals_average_the_rate_and_repeat_for_a_seed(self):
        requests = rate_requests(4, 5000, 100, 10, poisson=True, seed=7)
        gaps = [b["timestamp"] - a["timestamp"] for a, b in itertools.pairwise(requests)]
        assert sum(gaps) / len(gaps) == pytest.approx(250, rel=0.05)
        assert len(set(gaps)) > 1000
        assert requests == rate_requests(4, 5000, 100, 10, poisson=True, seed=7)

    def test_capacity_times_the_rate_is_the_highest_rate_kept_up_with(self):
        # A 1000-token prompt is 2 s of work for a TP=1 worker; at 1 a second, round robin over three
        # workers gives the busiest 134 of 400 requests, 268 s of work in 399 s, so 80% busy at 1.19/s
        replay = Replay(rate_requests(1, 400, 1000, 10))
        best = rank_layouts(replay, cluster=Cluster(1, 4), pool_tokens=POOLS, speeds=SPEEDS)[0]
        assert best.layout == Layout(1, 3, 1, 1)
        assert best.capacity == pytest.approx(399 * 0.8 / 268, rel=0.01)


def _row(session, index, prompt, prefix, output, first, last):
    """A call in the format inference-perf's tracelab_trace_replay reads, its timing events at *first* and *last* s."""
    return {
        "session_id": session,
        "round_index": index,
        "input_tokens_total": prompt,
        "prefix_tokens": prefix,
        "output_tokens": output,
        "timing_events": [
            {"event_type": "user_message", "timestamp": f"2026-06-06T00:00:{first:06.3f}Z"},
            {"event_type": "text", "timestamp": f"2026-06-06T00:00:{last:06.3f}Z"},
        ],
    }


class TestSessions:
    def test_calls_paused_from_the_last_event_before(self):
        rows = [
            [_row("s", 0, 1000, 0, 10, 1.0, 4.0), _row("s", 1, 1500, 1000, 20, 12.0, 15.0)],
            [_row("t", 0, 7, 0, 1, 0, 1)],
        ]
        assert session_calls(rows, max_pause_s=5) == [
            [SessionCall(1000, 0, 10, 0.0), SessionCall(1500, 1000, 20, 5.0)],
            [SessionCall(7, 0, 1, 0.0)],
        ]
        assert session_calls(rows)[0][1].pause_s == 8.0

    def test_calls_timed_as_inference_perf_times_them(self):
        # The answer ends at its tool call, not the usage report written after the tool ran; the next
        # call is sent at its last tool result
        first, second = _row("s", 0, 1000, 0, 10, 1.0, 4.0), _row("s", 1, 1500, 1000, 20, 6.0, 15.0)
        first["timing_events"] += [
            {"event_type": "tool_call", "timestamp": "2026-06-06T00:00:05.000Z"},
            {"event_type": "usage_report", "timestamp": "2026-06-06T00:00:09.000Z"},
        ]
        second["timing_events"].insert(1, {"event_type": "tool_result", "timestamp": "2026-06-06T00:00:08.000Z"})
        assert session_calls([[first, second]])[0][1].pause_s == 3.0

    def test_a_call_follows_the_previous_answer_and_its_pause_and_keeps_its_prefix(self):
        sessions = [[SessionCall(1024, 0, 1), SessionCall(1536, 1024, 1, 2.0)], [SessionCall(512, 0, 1)]]
        requests = session_requests(sessions, 1, lambda _request: 3.0)
        # One at a time: the second call 3 s + 2 s after the first; the next session when the first ends
        assert [r["timestamp"] for r in requests] == [0, 5000, 8000]
        assert [r["call"] for r in requests] == [0, 1, 0]
        first, second, other = (r["hash_ids"] for r in requests)
        assert second[:2] == first and len(second) == 3 and not set(other) & set(second)
        # Two at a time: both sessions start at once
        assert [r["timestamp"] for r in session_requests(sessions, 2)] == [0, 0, 2000]

    def test_capacity_is_the_most_sessions_at_once_prefill_keeps_up_with(self):
        # Four calls of 1000 new tokens, 2 s of prefill each on one GPU, with 8 s pauses between them:
        # a session keeps prefill about 25% busy, so 3 at once stay under 80% (70%), 4 do not (89%)
        sessions = [[SessionCall(1000, 0, 10, 8.0)] * 4 for _ in range(40)]
        best = rank_session_layouts(sessions, cluster=Cluster(1, 2), pool_tokens=POOLS, speeds=SPEEDS)[0]
        assert best.layout == Layout(1, 1, 1, 1)
        assert (best.capacity, best.limits) == (3, "prefill")
        assert best.forecast.prefill_busy <= 0.8

    def test_capacity_stops_at_the_first_count_that_misses_a_target(self, monkeypatch):
        # Decode's peak KV cache depends on which sessions overlap: 3 at once miss the target where
        # 4 to 6 meet it, so the capacity is 2, where a bisect of 1 to 6 would find 6
        held = {1, 2, 4, 5, 6}
        monkeypatch.setattr(config_advisor, "_session_replay", lambda _sessions, concurrent, *_: concurrent)
        monkeypatch.setattr(
            config_advisor,
            "_forecast_within",
            lambda concurrent, *_args, **_kwargs: Forecast(0.1, 0.0, 0.5) if concurrent in held else None,
        )
        option = config_advisor._session_option([], Layout(1, 1, 1, 1), 1, 1, 6, POOLS, SPEEDS, Targets(), None)
        assert option is not None and option.capacity == 2

    def test_only_workers_that_hold_the_served_context(self):
        sessions = [[SessionCall(1000, 0, 10, 8.0)] * 4 for _ in range(40)]
        pools = {1: 50_000, 2: 100_000}
        ranked = rank_session_layouts(
            sessions, cluster=Cluster(1, 4), pool_tokens=pools, speeds=SPEEDS, max_model_len=65_536
        )
        assert ranked and all(o.layout.prefill_tp == o.layout.decode_tp == 2 for o in ranked)

    def test_decode_slows_with_the_requests_it_holds(self):
        # Prefill takes no time; an answer's 100 tokens take 0.01 s a token alone, 0.1 s with two held
        sessions = [[SessionCall(1, 0, 100)] for _ in range(4)]
        speeds = Speeds({1: 1e12}, {1: 0.01}, 1.0, decode_by_load={1: {1: 0.01, 2: 0.1}}, decode_counted=frozenset({1}))
        replay = config_advisor._session_replay(sessions, 2, Layout(1, 1, 1, 1), POOLS, speeds)
        # The first answer, alone, takes 1 s; the second, beside it, 10 s: the next sessions start then
        assert replay.arrival_s == pytest.approx([0.0, 0.0, 1.0, 10.0])
