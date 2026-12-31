# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

import itertools
import json
import threading
from unittest.mock import MagicMock

import pytest

from production_test_framework.ssh import CommandResult
from production_test_framework.vllm import speed_probe
from production_test_framework.vllm.config_advisor import Speeds


def _response(body=None, lines=()):
    response = MagicMock()
    response.json.return_value = body
    response.iter_lines.return_value = list(lines)
    return response


def _stream(tokens):
    """A streamed completion of *tokens* chunks of text, then the server's count, as SSE lines."""
    chunks = [{"choices": [{"text": "a"}]} for _ in range(tokens)]
    chunks.append({"choices": [], "usage": {"completion_tokens": tokens}})
    return [b"data: " + json.dumps(chunk).encode() for chunk in chunks] + [b"", b"data: [DONE]"]


class _ThreadClock:
    """A clock that ticks *step* seconds each time a thread reads it, on its own count."""

    def __init__(self, step):
        self.step = step
        self.local = threading.local()

    def __call__(self):
        self.local.now = getattr(self.local, "now", -self.step) + self.step
        return self.local.now


class TestPrefill:
    def test_prompt_tokens_over_the_time_all_took_after_a_warm_up(self):
        post = MagicMock(return_value=_response({"usage": {"prompt_tokens": 1000}}))
        clock = iter([10.0, 12.0]).__next__
        assert speed_probe.prefill_tokens_per_s("http://w", "m", count=8, post=post, clock=clock) == 4000
        assert post.call_count == 9
        prompts = [call.kwargs["json"]["prompt"] for call in post.call_args_list]
        # Each starts its own way, so no prefix cache helps
        assert len({prompt.split()[0] for prompt in prompts}) == 9
        assert all(call.kwargs["json"]["max_tokens"] == 1 for call in post.call_args_list)


def _metrics(pushed):
    """A prefill worker's Prometheus metrics: the bytes it pushed, in two series."""
    response = MagicMock()
    response.text = f"""# HELP vllm:nixl_bytes_transferred Bytes
vllm:nixl_bytes_transferred_sum{{engine="0"}} {pushed / 2}
vllm:nixl_bytes_transferred_sum{{engine="1"}} {pushed / 2}
vllm:nixl_bytes_transferred_count{{engine="0"}} 99
vllm:num_requests_running 0
"""
    return response


class TestPush:
    def test_a_requests_seconds_a_byte_by_the_requests_pushing_at_once(self):
        post = MagicMock(return_value=_response({"usage": {"prompt_tokens": 1000}}))
        # One request pushes 8 MB in 0.5 s, then four push 32 MB in 2 s
        pushed = iter([8e6, 16e6, 16e6, 48e6])
        get = MagicMock(side_effect=lambda *a, **k: _metrics(next(pushed)))
        clock = iter([10.0, 10.5, 20.0, 22.0]).__next__
        by_load = speed_probe.push_seconds_by_load(
            "http://router", "m", ["http://p"], loads=(1, 4), post=post, get=get, clock=clock
        )
        assert by_load == {1: pytest.approx(0.5 / 8e6), 4: pytest.approx(2.0 * 4 / 32e6)}
        # One untimed request, then each batch sent together, of prompts that share no prefix, each
        # first cached on the prefill worker
        router, prefill = "http://router/v1/completions", "http://p/v1/completions"
        urls = [call.args[0] for call in post.call_args_list]
        assert urls == [router, prefill, router, *[prefill] * 4, *[router] * 4]
        prompts = [call.kwargs["json"]["prompt"] for call in post.call_args_list]
        assert prompts[1] == prompts[2] and sorted(prompts[3:7]) == sorted(prompts[7:])
        assert len({prompt.split()[0] for prompt in prompts}) == 6
        assert get.call_args.args == ("http://p/metrics",)

    def test_each_prefill_worker_opens_its_connections_untimed(self):
        post = MagicMock(return_value=_response({"usage": {"prompt_tokens": 1000}}))
        get = MagicMock(side_effect=lambda *a, **k: _metrics(8e6 * get.call_count))
        speed_probe.push_seconds_by_load(
            "http://router",
            "m",
            ["http://p0", "http://p1"],
            loads=(1,),
            post=post,
            get=get,
            clock=iter([0, 1]).__next__,
        )
        urls = [call.args[0] for call in post.call_args_list]
        assert urls[:2] == ["http://router/v1/completions"] * 2
        assert sorted(urls[2:4]) == ["http://p0/v1/completions", "http://p1/v1/completions"]

    def test_no_pushes_counted_is_an_error(self):
        post = MagicMock(return_value=_response({"usage": {"prompt_tokens": 1000}}))
        get = MagicMock(return_value=_metrics(0))
        with pytest.raises(ValueError, match="counted no KV cache pushes"):
            speed_probe.push_seconds_by_load("http://router", "m", ["http://p"], loads=(1,), post=post, get=get)


class TestDecode:
    def test_seconds_from_the_first_text_to_the_last_over_the_tokens_after_the_first(self):
        clock = itertools.count(0, 0.5).__next__
        assert speed_probe._stream_seconds_per_token(_stream(4), clock) == pytest.approx(1.5 / 3)

    def test_fewer_than_two_tokens_give_nothing_to_time(self):
        assert speed_probe._stream_seconds_per_token(_stream(1), itertools.count().__next__) is None

    def test_each_load_is_a_batch_sent_together(self):
        post = MagicMock(side_effect=lambda *a, **k: _response({"usage": {"prompt_tokens": 1}}, _stream(5)))
        by_load = speed_probe.decode_seconds_by_load("http://w", "m", loads=(1, 4), post=post, clock=_ThreadClock(0.02))
        assert by_load == {1: pytest.approx(0.02), 4: pytest.approx(0.02)}
        # One to cache the shared prompt, then each batch after an untimed one of its size
        assert post.call_count == 1 + 2 * (1 + 4)
        tokens = [call.kwargs["json"]["max_tokens"] for call in post.call_args_list[1:]]
        warm, timed = speed_probe.DECODE_WARM_TOKENS, speed_probe.DECODE_TOKENS
        assert tokens == [warm] + [timed] + [warm] * 4 + [timed] * 4
        sent = post.call_args.kwargs["json"]
        assert sent["ignore_eos"] and sent["stream"] and sent["stream_options"] == {"include_usage": True}

    def test_the_batch_shares_a_long_prompt_cached_first(self):
        post = MagicMock(side_effect=lambda *a, **k: _response({"usage": {"prompt_tokens": 1}}, _stream(5)))
        speed_probe.decode_seconds_by_load(
            "http://w", "m", loads=(2,), context_words=500, post=post, clock=_ThreadClock(0.02)
        )
        warm, *batch = [call.kwargs["json"] for call in post.call_args_list]
        assert warm["max_tokens"] == 1 and len(warm["prompt"].split()) == 501
        assert all(sent["prompt"].startswith(warm["prompt"]) for sent in batch)
        assert batch[0]["prompt"] != batch[1]["prompt"]


def test_probe_speeds_at_the_workers_size(monkeypatch):
    monkeypatch.setattr(speed_probe, "prefill_tokens_per_s", lambda *a, **k: 5000.0)
    monkeypatch.setattr(speed_probe, "decode_seconds_by_load", lambda *a, **k: {4: 0.03, 1: 0.02})
    speeds = speed_probe.probe_speeds("http://w", "m", 4)
    assert speeds.prefill_at(4) == 5000
    assert speeds.inter_token_at(4) == 0.02
    assert speeds.inter_token_by_load(4)(4) == 0.03


def test_probe_speeds_times_only_the_loads_the_pool_holds(monkeypatch):
    asked = {}
    monkeypatch.setattr(
        speed_probe, "prefill_tokens_per_s", lambda *a, words, **k: asked.update(prefill_words=words) or 5000.0
    )

    def by_load(*args, loads, context_words, **kwargs):
        asked.update(loads=loads, context_words=context_words)
        return dict.fromkeys(loads, 0.02)

    monkeypatch.setattr(speed_probe, "decode_seconds_by_load", by_load)
    # 16 requests of 2000 + 128 tokens fill 34048 of a 40000-token pool, 64 would not fit
    speed_probe.probe_speeds("http://w", "m", 4, context_words=2000, pool_tokens=40_000)
    assert asked == {"loads": [1, 4, 16], "context_words": 2000, "prefill_words": speed_probe.PREFILL_WORDS}
    # One request even when it does not fit
    speed_probe.probe_speeds("http://w", "m", 4, context_words=2000, pool_tokens=1000)
    assert asked["loads"] == [1]
    # No longer than the model's length allows, with room for the answer, prefill's prompts too
    speed_probe.probe_speeds("http://w", "m", 4, context_words=9000, max_model_len=4096)
    assert asked["context_words"] == 4096 - 2 * speed_probe.DECODE_TOKENS
    speed_probe.probe_speeds("http://w", "m", 4, context_words=9000, max_model_len=3000)
    assert asked["prefill_words"] == 3000 - 2 * speed_probe.DECODE_TOKENS


def test_probe_speeds_needs_tokens_to_time(monkeypatch):
    monkeypatch.setattr(speed_probe, "prefill_tokens_per_s", lambda *a, **k: 5000.0)
    monkeypatch.setattr(speed_probe, "decode_seconds_by_load", lambda *a, **k: {})
    with pytest.raises(ValueError, match="no tokens"):
        speed_probe.probe_speeds("http://w", "m", 4)


def test_speeds_saved_load_as_they_were(tmp_path):
    speeds = Speeds({4: 5000.0}, {4: 0.02}, decode_by_load={4: {1: 0.02, 16: 0.04}})
    path = tmp_path / "probe" / "host1.json"
    speed_probe.save_speeds(path, speeds, model="m", sku="g")
    assert speed_probe.load_speeds(path) == (speeds, {"model": "m", "sku": "g"})


def _host(name, *, tool=True, device="mlx5_3", outputs=("",)):
    """A host with *device* for any address, whose ``ib_write_bw`` prints each of *outputs* in turn, then the last."""
    host = MagicMock(hostname=name)
    host.which.return_value = tool
    host.shell.return_value = CommandResult(0 if device else 2, f"{device}:1\n" if device else "", "")
    outputs = list(outputs)

    def run(command, timeout=60):
        output = outputs.pop(0) if len(outputs) > 1 else outputs[0]
        return CommandResult(0 if output else 1, output, "" if output else "connection refused")

    host.run.side_effect = run
    host.argv.side_effect = lambda command, shared_connection=True: ["ssh", name, *command]
    return host


IB_WRITE_BW = """\
---------------------------------------------------------------------------------------
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 1048576    55000          0.00               92.30                0.011003
---------------------------------------------------------------------------------------
"""


class TestLink:
    @pytest.fixture(autouse=True)
    def no_wait(self, monkeypatch):
        monkeypatch.setattr(speed_probe, "LINK_SETTLE_S", 0)
        monkeypatch.setattr("production_test_framework.vllm.server.network_interface", lambda host, address: "ens1")
        self.popen = MagicMock()
        monkeypatch.setattr(speed_probe.subprocess, "Popen", self.popen)

    def test_the_average_of_ib_write_bw_in_bytes_a_second(self):
        server, client = _host("host3"), _host("host1", outputs=[IB_WRITE_BW])
        assert speed_probe.link_bytes_per_s(server, "10.0.0.2", client, "10.0.0.1") == pytest.approx(92.3e9 / 8)
        listener = self.popen.call_args.args[0]
        assert listener[:2] == ["ssh", "host3"] and "mlx5_3" in listener and "10.0.0.2" not in listener
        sent = client.run.call_args.args[0]
        assert sent[-1] == "10.0.0.2" and "-R" in sent

    @pytest.mark.parametrize(
        ("server", "problem"),
        [(_host("host3", tool=False), "no ib_write_bw"), (_host("host3", device=None), "no RDMA device")],
    )
    def test_a_host_without_the_tool_or_a_device_is_refused(self, server, problem):
        with pytest.raises(speed_probe.LinkProbeError, match=problem):
            speed_probe.link_bytes_per_s(server, "10.0.0.2", _host("host1", outputs=[IB_WRITE_BW]), "10.0.0.1")
        self.popen.assert_not_called()

    def test_a_failed_test_says_why_after_trying_again(self):
        client = _host("host1")
        with pytest.raises(speed_probe.LinkProbeError, match="3 times: connection refused"):
            speed_probe.link_bytes_per_s(_host("host3"), "10.0.0.2", client, "10.0.0.1")
        assert self.popen.call_count == 3

    def test_a_client_too_early_tries_again(self):
        client = _host("host1", outputs=["", IB_WRITE_BW])
        assert speed_probe.link_bytes_per_s(_host("host3"), "10.0.0.2", client, "10.0.0.1") == pytest.approx(92.3e9 / 8)
        assert self.popen.call_count == 2
