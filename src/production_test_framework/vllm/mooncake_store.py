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
from pathlib import Path
from typing import Any

import requests

from ..docker import ImageBuildError, build_image, docker_argv
from ..host import Host
from .kv_connectors import multi_connector
from .metrics import metric_values

__all__ = [
    "MASTER_METRICS_PORT",
    "MASTER_RPC_PORT",
    "MooncakeStore",
    "client_port",
    "master_answers",
    "master_capacity",
    "master_metrics_url",
    "mooncake_version",
    "rdma_devices",
    "store_server_image",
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
#: What a container needs to use the host's RDMA devices
RDMA_FLAGS = ("--device", "/dev/infiniband", "--cap-add", "IPC_LOCK", "--ulimit", "memlock=-1")
CONFIG_PATH = "/tmp/mooncake.json"
#: The Dockerfile of the image a store server without GPUs runs: the vLLM image's Mooncake needs CUDA
STORE_SERVER_DIR = Path(__file__).parent / "mooncake_store_server"
STORE_SERVER_BASE = "python:3.12-slim"
#: Prints the version of the Mooncake package in a vLLM image, whichever CUDA build it is
MOONCAKE_VERSION_SCRIPT = (
    "import importlib.metadata as m; "
    "print(next(d.version for d in m.distributions() "
    "if (d.metadata['Name'] or '').startswith('mooncake-transfer-engine')))"
)

#: One "device:port state rate" line per port, such as "mlx5_0:1 4: ACTIVE 400 Gb/sec (4X NDR)"
RDMA_PORTS = (
    'for p in /sys/class/infiniband/*/ports/*; do [ -e "$p" ] || continue; d=${p%/ports/*}; '
    'echo "${d##*/}:${p##*/} $(cat "$p/state") $(cat "$p/rate")"; done'
)


def client_port(master_port: int) -> int:
    """The port a store server's client listens on, beside a master on *master_port*: the one after it."""
    return master_port + 1


def master_metrics_url(hostname: str, port: int = MASTER_METRICS_PORT) -> str:
    return f"http://{hostname}:{port}/metrics"


def master_capacity(metrics_url: str) -> int | None:
    """The bytes mounted with the Mooncake master whose metrics are at *metrics_url*, or None if no master is there."""
    try:
        response = requests.get(metrics_url, timeout=PROBE_TIMEOUT)
    except requests.RequestException:
        return None
    found = metric_values(response.text).get(MASTER_CAPACITY) if response.ok else None
    return int(found[0]) if found else None


def master_answers(metrics_url: str) -> bool:
    """Whether a Mooncake master serves its metrics at *metrics_url*."""
    return master_capacity(metrics_url) is not None


def mooncake_version(host: Host, image: str, timeout: int) -> str:
    """
    The version of the Mooncake package in the vLLM *image* on *host*, pulling it within *timeout*
    seconds if needed. Raises :class:`ImageBuildError` if docker cannot run it.
    """
    argv = docker_argv("run", "--rm", "--entrypoint", "python3", image, "-c", MOONCAKE_VERSION_SCRIPT)
    found = host.run(argv, timeout=timeout)
    if not found.success:
        error = (found.stderr or found.stdout).strip().splitlines()[-1:]
        raise ImageBuildError(f"could not read the Mooncake version in {image} on {host}: {' '.join(error)}")
    return found.stdout.strip()


def store_server_image(host: Host, version: str) -> str:
    """The image a store server runs, with Mooncake *version* built without CUDA, built on *host* unless it is there."""
    return build_image(
        host,
        STORE_SERVER_BASE,
        f"mooncake-store-{version}",
        STORE_SERVER_DIR,
        "Mooncake",
        {"MOONCAKE_VERSION": version},
    )


def rdma_ports(host: Host) -> dict[str, str]:
    """
    *host*'s RDMA devices with a link up, only the fastest when their speeds differ, each with its
    fastest port with a link up as UCX names it (``mlx5_0:1``), by device, in order.
    """
    found: dict[str, tuple[str, float]] = {}
    for line in host.shell(RDMA_PORTS).stdout.splitlines():
        if port := re.match(r"((\S+?):\d+) \d+: ACTIVE ([\d.]+) Gb/sec", line):
            if float(port[3]) > found.get(port[2], ("", 0.0))[1]:
                found[port[2]] = (port[1], float(port[3]))
    fastest = max((rate for _, rate in found.values()), default=0)
    return {device: found[device][0] for device in sorted(found) if found[device][1] == fastest}


def rdma_devices(host: Host) -> list[str]:
    """*host*'s RDMA devices with a link up, only the fastest when their speeds differ."""
    return list(rdma_ports(host))


@dataclass(frozen=True)
class MooncakeStore:
    """
    The store a deployment starts: a master, and *segment_size* of host memory from each GPU of
    the workers that use it. Those are the prefill workers, or every worker when aggregated;
    decode workers get their KV cache from prefill alone. Needs a vLLM with MooncakeStoreConnector.
    *device_name* is the RDMA devices used, separated by commas.

    With a *host*, a store server that other machines reach at *address*, the master runs there,
    beside one store client that holds the whole *segment_size*, and the workers give none of
    their own. The master listens on *master_port* and serves its metrics on *metrics_port*, and
    the client listens on the port after *master_port*.
    """

    segment_size: str = "16GB"
    protocol: str = "tcp"
    device_name: str = ""
    host: str | None = None
    address: str | None = None
    master_port: int = MASTER_RPC_PORT
    metrics_port: int = MASTER_METRICS_PORT

    @property
    def client_port(self) -> int:
        """The store server's client's port; see :func:`client_port`."""
        return client_port(self.master_port)

    def metrics_url(self, hostname: str) -> str:
        """The master's metrics URL: on the store server, else on *hostname*."""
        return master_metrics_url(self.host and Host(self.host).hostname or hostname, self.metrics_port)

    def master_command(self) -> list[str]:
        return [
            "mooncake_master",
            f"--rpc_port={self.master_port}",
            f"--metrics_port={self.metrics_port}",
            f"--default_kv_lease_ttl={LEASE_MS}",
        ]

    def device(self, rdma: str | None) -> str:
        """
        The RDMA devices named by *rdma*, UCX devices such as ``mlx5_0:1`` separated by commas, else
        *device_name*.
        """
        return ",".join(name.partition(":")[0] for name in rdma.split(",")) if rdma else self.device_name

    def client_command(self, rdma: str | None = None) -> list[str]:
        """The store server's client, over RDMA on *rdma*, its address's RDMA device, else on *device_name*."""
        return [
            "mooncake_client",
            f"--master_server_address={self.address}:{self.master_port}",
            "--metadata_server=P2PHANDSHAKE",
            f"--protocol={self.protocol}",
            f"--device_names={self.device(rdma)}" if self.protocol == "rdma" else "--device_names=",
            f"--host={self.address}",
            f"--port={self.client_port}",
            f"--global_segment_size={self.segment_size}",
        ]

    def worker_env(self) -> dict[str, str]:
        # Without a fixed seed each worker hashes the same prefix to its own keys.
        return {"MOONCAKE_CONFIG_PATH": CONFIG_PATH, "PYTHONHASHSEED": "0"}

    def worker_flags(self) -> list[str]:
        """The ``docker run`` flags for RDMA. Without the devices Mooncake falls back to TCP with only a warning."""
        if self.protocol != "rdma":
            return []
        return list(RDMA_FLAGS)

    def worker_command(
        self, argv: list[str], *, master: str | None = None, local: str | None = None, rdma: str | None = None
    ) -> str:
        """
        The shell command that writes the store's config in the container, then runs *argv*: the
        master on the store's server, else at *master*, else on the worker's own host, and the
        worker's end served at *local*, where the others reach it, else where Mooncake finds;
        over RDMA, on *rdma*, the RDMA device of that address, else on *device_name*. With a
        store server the worker gives no segment.
        """
        master = self.address if self.host else master
        config = {
            "metadata_server": "P2PHANDSHAKE",
            "master_server_address": f"{master or 'localhost'}:{self.master_port}",
            "protocol": self.protocol,
            "device_name": self.device(rdma if self.protocol == "rdma" else None),
            "mode": "standalone-store" if self.host else "embedded",
            "global_segment_size": 0 if self.host else self.segment_size,
            **({"local_hostname": local} if local else {}),
        }
        return f"printf %s {shlex.quote(json.dumps(config))} > {CONFIG_PATH} && exec {shlex.join(argv)}"

    def transfer_config(self, transfer: dict[str, Any] | None) -> dict[str, Any]:
        """``--kv-transfer-config`` for a worker using the store, beside the P to D *transfer* connector if any."""
        return multi_connector(transfer, {"kv_connector": STORE_CONNECTOR, "kv_role": "kv_both"})
