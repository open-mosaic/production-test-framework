# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
A Mooncake store (https://github.com/kvcache-ai/Mooncake), the KV cache pool in host memory that
vLLM workers share: how vLLM is started with one, and whether a master is running.
"""

import json
import re
import shlex
from dataclasses import dataclass
from typing import Any

import requests

from ..host import Host

__all__ = [
    "MASTER_METRICS_PORT",
    "MASTER_RPC_PORT",
    "MooncakeStore",
    "master_answers",
    "master_metrics_url",
    "rdma_devices",
]

MASTER_RPC_PORT = 50051
MASTER_METRICS_PORT = 9003
#: A gauge every master reports, so another service on its port is not taken for one
MASTER_CAPACITY = "master_total_capacity_bytes"
PROBE_TIMEOUT = 5

#: How long a block checked for stays readable. The master's default, 10 s, can be shorter than a long
#: prompt's load over TCP, and vLLM fails a request whose load outlasts it.
LEASE_MS = 60_000
#: The master's defaults: above this share of its capacity it evicts down to this share less of its keys
HIGH_WATERMARK = 0.9
EVICTION_RATIO = 0.05

STORE_CONNECTOR = "MooncakeStoreConnector"
CONFIG_PATH = "/tmp/mooncake.json"

#: One "device state rate" line per port, such as "mlx5_0 4: ACTIVE 400 Gb/sec (4X NDR)"
RDMA_PORTS = (
    'for p in /sys/class/infiniband/*/ports/*; do [ -e "$p" ] || continue; d=${p%/ports/*}; '
    'echo "${d##*/} $(cat "$p/state") $(cat "$p/rate")"; done'
)


def master_metrics_url(hostname: str, port: int = MASTER_METRICS_PORT) -> str:
    return f"http://{hostname}:{port}/metrics"


def master_answers(metrics_url: str) -> bool:
    """Whether a Mooncake master serves its metrics at *metrics_url*."""
    try:
        response = requests.get(metrics_url, timeout=PROBE_TIMEOUT)
    except requests.RequestException:
        return False
    return response.ok and MASTER_CAPACITY in response.text


def rdma_devices(host: Host) -> list[str]:
    """*host*'s RDMA devices with a link up, only the fastest when their speeds differ."""
    rates: dict[str, float] = {}
    for line in host.shell(RDMA_PORTS).stdout.splitlines():
        if port := re.match(r"(\S+) \d+: ACTIVE ([\d.]+) Gb/sec", line):
            rates[port[1]] = max(float(port[2]), rates.get(port[1], 0))
    return sorted(device for device, rate in rates.items() if rate == max(rates.values()))


@dataclass(frozen=True)
class MooncakeStore:
    """
    The store a deployment starts: a master, and *segment_size* of host memory from each GPU of
    the workers that use it. Those are the prefill workers, or every worker when aggregated;
    decode workers get their KV cache from prefill alone. Needs a vLLM with MooncakeStoreConnector.
    *device_name* is the RDMA devices used, separated by commas.
    """

    segment_size: str = "16GB"
    protocol: str = "tcp"
    device_name: str = ""

    def master_command(self) -> list[str]:
        return [
            "mooncake_master",
            f"--rpc_port={MASTER_RPC_PORT}",
            f"--metrics_port={MASTER_METRICS_PORT}",
            f"--default_kv_lease_ttl={LEASE_MS}",
        ]

    def uses_store(self, role: str) -> bool:
        return role != "decode"

    def worker_env(self) -> dict[str, str]:
        # Without a fixed seed each worker hashes the same prefix to its own keys.
        return {"MOONCAKE_CONFIG_PATH": CONFIG_PATH, "PYTHONHASHSEED": "0"}

    def worker_flags(self) -> list[str]:
        """The ``docker run`` flags for RDMA. Without the devices Mooncake falls back to TCP with only a warning."""
        if self.protocol != "rdma":
            return []
        return ["--device", "/dev/infiniband", "--cap-add", "IPC_LOCK", "--ulimit", "memlock=-1"]

    def worker_command(self, argv: list[str]) -> str:
        """The shell command that writes the store's config in the container, then runs *argv*."""
        config = {
            "metadata_server": "P2PHANDSHAKE",
            "master_server_address": f"localhost:{MASTER_RPC_PORT}",
            "protocol": self.protocol,
            "device_name": self.device_name,
            "mode": "embedded",
            "global_segment_size": self.segment_size,
        }
        return f"printf %s {shlex.quote(json.dumps(config))} > {CONFIG_PATH} && exec {shlex.join(argv)}"

    def transfer_config(self, transfer: dict[str, Any] | None) -> dict[str, Any]:
        """``--kv-transfer-config`` for a worker using the store, beside the P to D *transfer* connector if any."""
        store = {"kv_connector": STORE_CONNECTOR, "kv_role": "kv_both"}
        if transfer is None:
            return store
        return {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [transfer, store]},
        }
