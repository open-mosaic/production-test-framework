# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Quick tests of a cluster's speeds for the configuration advisor, before any benchmark run.

:func:`probe_speeds` sends a running vLLM worker prompts of a known length, then batches of requests
that each write a known number of tokens, and returns :class:`~config_advisor.Speeds` at the
worker's tensor parallel size: the prompt tokens it computes a second, and its seconds between two
tokens by the requests it holds. Those include what the worker's GPUs spend talking to each other,
over PCIe or NVLink. :func:`link_bytes_per_s` measures the RDMA link between two hosts with
``ib_write_bw`` (perftest), for the KV cache moving from prefill to decode, and
:func:`push_seconds_by_load` how fast vLLM itself pushes it, through a running disaggregated
deployment: in pieces of a KV cache block, one layer, one decode GPU, far slower than the link
carries large messages.
"""

import json
import re
import statistics
import subprocess
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import requests

from production_test_framework.helper import parallel_map
from production_test_framework.host import Host
from production_test_framework.vllm.metrics import NIXL_BYTES_TOTAL, metric_values
from production_test_framework.vllm.server import rdma_device
from production_test_framework.workload.config_advisor import Speeds

__all__ = [
    "DECODE_CONTEXT_WORDS",
    "DECODE_LOADS",
    "LinkProbeError",
    "decode_seconds_by_load",
    "fitting_words",
    "link_bytes_per_s",
    "load_speeds",
    "prefill_tokens_per_s",
    "probe_speeds",
    "push_seconds_by_load",
    "save_speeds",
]

#: Words in each prompt :func:`prefill_tokens_per_s` sends: about as many tokens
PREFILL_WORDS = 4000
#: Prompts it sends, and how many at once, so that the worker batches them as it would under load
PREFILL_REQUESTS = 16
PREFILL_CONCURRENCY = 4
#: The requests a decode worker holds at once in each batch :func:`decode_seconds_by_load` sends
DECODE_LOADS = (1, 4, 16, 64)
#: Tokens each request of a batch writes, after a prompt of about as many tokens as these words
DECODE_TOKENS = 128
#: Tokens each request of an untimed batch of the same size writes first: vLLM builds some kernels
#: the first time it sees a batch size, which stalls that batch for seconds
DECODE_WARM_TOKENS = 8
DECODE_CONTEXT_WORDS = 1000
#: The share of a worker's KV cache pool a batch may fill
DECODE_POOL_SHARE = 0.9
#: The requests pushing their KV caches at once in each batch :func:`push_seconds_by_load` sends
PUSH_LOADS = (1, 4, 16)
#: Seconds a probe request may take
REQUEST_TIMEOUT = 600
#: Seconds ``ib_write_bw`` runs, and the message size and queue pairs it uses: large, as KV cache blocks are
LINK_SECONDS = 5
LINK_MESSAGE_BYTES = 1 << 20
LINK_QUEUE_PAIRS = 4
#: Seconds the listening ``ib_write_bw`` gets to start before the other connects, and the tries
LINK_SETTLE_S = 2.0
LINK_ATTEMPTS = 3

#: requests.post or requests.get, or a stand-in for them
Http = Callable[..., requests.Response]


class LinkProbeError(RuntimeError):
    """The link between two hosts could not be measured."""


def fitting_words(words: int, max_model_len: int | None) -> int:
    """*words*, as prompt tokens, cut to leave room for an answer within *max_model_len* when given."""
    return min(words, max_model_len - 2 * DECODE_TOKENS) if max_model_len else words


def _prompt(words: int) -> str:
    """A prompt of about *words* tokens that shares no prefix with any other: it starts with a fresh id."""
    return f"{uuid.uuid4().hex} " + "the " * words


def _prompt_tokens(url: str, model: str, prompt: str, post: Http) -> int:
    """The prompt tokens the vLLM server at *url* counts in *prompt*, answering it with one token."""
    response = post(
        f"{url}/v1/completions",
        json={"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return int(response.json()["usage"]["prompt_tokens"])


def prefill_tokens_per_s(
    url: str,
    model: str,
    *,
    words: int = PREFILL_WORDS,
    count: int = PREFILL_REQUESTS,
    concurrency: int = PREFILL_CONCURRENCY,
    post: Http = requests.post,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """
    The prompt tokens a second the vLLM server at *url* computes for *count* prompts of about *words*
    tokens, *concurrency* at a time, each answered with one token, after one to warm it up. The
    tokens are the server's own count.
    """
    _prompt_tokens(url, model, _prompt(words), post)
    prompts = [_prompt(words) for _ in range(count)]
    start = clock()
    tokens = sum(parallel_map(lambda prompt: _prompt_tokens(url, model, prompt, post), prompts, concurrency))
    return tokens / (clock() - start)


def _stream_seconds_per_token(lines: Iterable[bytes], clock: Callable[[], float]) -> float | None:
    """
    The seconds between two tokens of one streamed completion: from its first text to its last, over
    the tokens after the first, as the server counts them at the end; None when it wrote fewer than two.
    """
    first = last = None
    tokens = 0
    for line in lines:
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        chunk = json.loads(line[len(b"data: ") :])
        if any(choice.get("text") for choice in chunk.get("choices") or []):
            last = clock()
            first = first if first is not None else last
        if usage := chunk.get("usage"):
            tokens = int(usage.get("completion_tokens") or 0)
    if first is None or tokens < 2:
        return None
    return (last - first) / (tokens - 1)


def decode_seconds_by_load(
    url: str,
    model: str,
    *,
    loads: Sequence[int] = DECODE_LOADS,
    context_words: int = DECODE_CONTEXT_WORDS,
    post: Http = requests.post,
    clock: Callable[[], float] = time.monotonic,
) -> dict[int, float]:
    """
    The seconds between two tokens of the vLLM server at *url* while it writes for each of *loads*
    requests at once: each batch starts together and writes :data:`DECODE_TOKENS` each, end of text
    ignored, after a prompt of about *context_words* tokens, as a decode worker reads the prompt's KV
    cache for each token. The prompts share all but their last words, cached by a first request, so
    that the batch starts writing at once. Each batch follows an untimed one of the same size, as a
    worker serving requests has met its batch sizes before. The mean over the batch's requests.
    """
    context = _prompt(context_words)
    _prompt_tokens(url, model, context, post)

    def send(tokens: int) -> float | None:
        response = post(
            f"{url}/v1/completions",
            json={
                "model": model,
                "prompt": f"{context}{uuid.uuid4().hex}",
                "max_tokens": tokens,
                "temperature": 0,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return _stream_seconds_per_token(response.iter_lines(), clock)

    by_load = {}
    for load in loads:
        parallel_map(send, [DECODE_WARM_TOKENS] * load, load)
        seconds = [s for s in parallel_map(send, [DECODE_TOKENS] * load, load) if s is not None]
        if seconds:
            by_load[load] = statistics.fmean(seconds)
    return by_load


def probe_speeds(
    url: str,
    model: str,
    tensor_parallel: int,
    *,
    context_words: int = DECODE_CONTEXT_WORDS,
    pool_tokens: int | None = None,
    max_model_len: int | None = None,
    post: Http = requests.post,
) -> Speeds:
    """
    :class:`Speeds` at *tensor_parallel* measured on the vLLM server at *url*, one worker of that
    size: its prefill speed, and its decode speed by load after prompts of about *context_words*
    tokens, within *max_model_len*, with the one at the lightest load as its inter-token time. Only
    the loads whose tokens fill at most :data:`DECODE_POOL_SHARE` of *pool_tokens*, the worker's KV
    cache, when given.
    """
    context_words = fitting_words(context_words, max_model_len)
    room = DECODE_POOL_SHARE * pool_tokens if pool_tokens else None
    loads = [load for load in DECODE_LOADS if room is None or load * (context_words + DECODE_TOKENS) <= room]
    prefill = prefill_tokens_per_s(url, model, words=fitting_words(PREFILL_WORDS, max_model_len), post=post)
    by_load = decode_seconds_by_load(
        url, model, loads=loads or [DECODE_LOADS[0]], context_words=context_words, post=post
    )
    if not by_load:
        raise ValueError(f"{url} wrote no tokens to time")
    return Speeds(
        {tensor_parallel: prefill}, {tensor_parallel: by_load[min(by_load)]}, decode_by_load={tensor_parallel: by_load}
    )


def _pushed_bytes(urls: Sequence[str], get: Http) -> float:
    """The bytes of KV cache the vLLM servers at *urls* have pushed, from their Prometheus metrics."""
    pushed = 0.0
    for url in urls:
        response = get(f"{url}/metrics", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        pushed += sum(metric_values(response.text).get(NIXL_BYTES_TOTAL, []))
    return pushed


def push_seconds_by_load(
    url: str,
    model: str,
    prefill_urls: Sequence[str],
    *,
    loads: Sequence[int] = PUSH_LOADS,
    words: int = DECODE_CONTEXT_WORDS,
    post: Http = requests.post,
    get: Http = requests.get,
    clock: Callable[[], float] = time.monotonic,
) -> dict[int, float]:
    """
    A request's seconds a byte of KV cache to reach decode, by the requests pushing at once, through
    the disaggregated vLLM deployment at *url* whose prefill workers serve their metrics at
    *prefill_urls*: for each of *loads*, as many prompts of about *words* tokens sent together, each
    answered with one token, over the bytes the workers count pushed. Each prompt is sent to every
    prefill worker first, straight, so that it is in their prefix caches: the batch then leaves
    prefill at once and its time is the pushes', waits behind each other included, which vLLM's own
    transfer times leave out. Decode has not seen the prompts, so it takes their whole KV cache. After
    one untimed request for each prefill worker, one after another, which the router sends to each in
    turn: each opens its connections to decode. Raises ValueError when the workers count no pushes.
    """
    for _ in prefill_urls:
        _prompt_tokens(url, model, _prompt(words), post)
    by_load = {}
    for load in loads:
        prompts = [_prompt(words) for _ in range(load)]
        cached = [(prefill, prompt) for prefill in prefill_urls for prompt in prompts]
        parallel_map(lambda sent: _prompt_tokens(sent[0], model, sent[1], post), cached, len(cached))
        before = _pushed_bytes(prefill_urls, get)
        start = clock()
        parallel_map(lambda prompt: _prompt_tokens(url, model, prompt, post), prompts, load)
        seconds = clock() - start
        if not (pushed := _pushed_bytes(prefill_urls, get) - before):
            raise ValueError(f"the prefill workers at {', '.join(prefill_urls)} counted no KV cache pushes")
        by_load[load] = seconds * load / pushed
    return by_load


def save_speeds(path: Path, speeds: Speeds, **about: Any) -> None:
    """Write *speeds* to *path* as JSON, with *about* (the model, the GPU, the hosts) beside them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                **about,
                "prefill_tokens_per_s": speeds.prefill_tokens_per_s,
                "inter_token_s": speeds.inter_token_s,
                "decode_by_load": speeds.decode_by_load,
            },
            indent=2,
        )
    )


def load_speeds(path: Path) -> tuple[Speeds, dict[str, Any]]:
    """The :class:`Speeds` :func:`save_speeds` wrote to *path*, and what it wrote beside them."""
    data = json.loads(path.read_text())

    def sizes(by_size: dict[str, Any]) -> dict[int, Any]:
        return {int(tp): value for tp, value in by_size.items()}

    speeds = Speeds(
        sizes(data.pop("prefill_tokens_per_s")),
        sizes(data.pop("inter_token_s")),
        decode_by_load={int(tp): sizes(curve) for tp, curve in data.pop("decode_by_load").items()},
    )
    return speeds, data


def _ib_write_bw(device: str, server_address: str | None = None) -> list[str]:
    command = [
        "ib_write_bw",
        "-d", device,
        "-R",
        "-F",
        "-D", str(LINK_SECONDS),
        "-s", str(LINK_MESSAGE_BYTES),
        "-q", str(LINK_QUEUE_PAIRS),
        "--report_gbits",
    ]  # fmt: skip
    return [*command, server_address] if server_address else command


#: The result line ``ib_write_bw`` prints: bytes, iterations, peak and average Gb/s, million messages a second
_RESULT = re.compile(r"^\s*\d+\s+\d+\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s*$", re.MULTILINE)


def _link_device(host: Host, address: str) -> str:
    """The RDMA device ``ib_write_bw`` uses on *host* for *address*; :class:`LinkProbeError` when it cannot."""
    if not host.which("ib_write_bw"):
        raise LinkProbeError(f"{host.hostname} has no ib_write_bw: install perftest")
    if not (device := rdma_device(host, address)):
        raise LinkProbeError(f"{host.hostname} has no RDMA device for {address}")
    return device.partition(":")[0]


def link_bytes_per_s(server: Host, server_address: str, client: Host, client_address: str) -> float:
    """
    The bytes a second RDMA writes carry from *client* to *server*, at the addresses they reach each
    other at, by ``ib_write_bw`` over their RDMA devices for those addresses (RoCE or InfiniBand).
    Raises :class:`LinkProbeError` when a host has no such device or no ``ib_write_bw``, or the test fails.
    """
    server_device = _link_device(server, server_address)
    client_device = _link_device(client, client_address)
    timeout = LINK_SECONDS + 30
    # The client may connect before the listener is up: try again, with a new listener
    for _ in range(LINK_ATTEMPTS):
        listener = subprocess.Popen(
            server.argv(["timeout", str(timeout), *_ib_write_bw(server_device)], shared_connection=False),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(LINK_SETTLE_S)
            result = client.run(
                ["timeout", str(timeout), *_ib_write_bw(client_device, server_address)], timeout=timeout + 10
            )
        finally:
            try:
                listener.wait(timeout=10)
            except subprocess.TimeoutExpired:
                listener.kill()
        if result.success and (found := _RESULT.findall(result.stdout)):
            return float(found[-1]) * 1e9 / 8
    raise LinkProbeError(
        f"ib_write_bw from {client.hostname} to {server.hostname} failed {LINK_ATTEMPTS} times: "
        f"{result.stderr.strip() or result.stdout.strip()}"
    )
