# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Start vLLM in docker on a machine for a test, and remove it after.

A deployment is one server (aggregated), or prefill and decode workers on their own GPUs and
ports behind vLLM Router (https://github.com/vllm-project/router) on the endpoint's port
(disaggregated), which hands each request's KV cache from prefill to decode over NIXL. It runs on a
:class:`~production_test_framework.host.Host`: this machine, or another one over ssh specified
by --agentx-target. Disaggregated workers can also run on other nodes (:class:`Node`), which the router
and the store's master on that host reach at their addresses. A Mooncake store can have a server of
its own, a node without GPUs that holds its memory.
"""

import ipaddress
import json
import logging
import re
import shlex
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from ..docker import ImageBuildError, docker_argv, force_remove_container, label_args, unique_container_name
from ..gpus import AMD, GPU_VENDORS, NVIDIA, AmdSmiError, GpuVendor, amd_smi_json, smi_number
from ..helper import poll_until
from ..host import Host
from ..workload.inferencex_workload import benchmark_option_argv
from .kv_connectors import cpu_offload_config, offloads
from .model_fit import (
    GIB,
    disk_shortfall,
    gpu_overhead_bytes,
    gpu_shortfall,
    kv_cache_advice,
    model_footprint,
    rope_override_problem,
)
from .mooncake_store import (
    RDMA_FLAGS,
    MooncakeStore,
    master_capacity,
    mooncake_version,
    rdma_ports,
    store_server_image,
)
from .push_patches import PushPatchError, push_heartbeat_image, push_router_image

__all__ = [
    "AMD",
    "GPU_VENDORS",
    "KV_CONNECTORS",
    "NVIDIA",
    "PULL_KV_LEASE_S",
    "PUSH_VLLM_IMAGES",
    "ROCM_VLLM_IMAGE",
    "ROUTER_IMAGE",
    "VLLM_IMAGE",
    "VLLM_IMAGES",
    "Gpu",
    "GpuVendor",
    "HostGpus",
    "Node",
    "Pool",
    "VllmDeployment",
    "VllmError",
    "VllmWorker",
    "aggregated_workers",
    "check_docker",
    "check_image_fits",
    "check_cpu_offload_fits",
    "default_image",
    "check_model_fits",
    "cuda_cache",
    "detect_gpus",
    "disaggregated_workers",
    "gpu_memory",
    "gpu_nics",
    "hf_cache",
    "link_speeds",
    "needed_gpus",
    "ipv4_addresses",
    "network_interface",
    "placed_workers",
    "serves",
]

_log = logging.getLogger(__name__)

VLLM_IMAGE = "openmosaic/mosaic-vllm:latest"
#: vLLM's ROCm build, for AMD GPUs. Not rocm/vllm:latest (vLLM 0.32): its nixl-rocm 1.4.0 moves
#: disaggregated KV transfers through host memory, not GPU to GPU; 0.34's nixl-rocm 1.5.0 does not.
ROCM_VLLM_IMAGE = "vllm/vllm-openai-rocm:v0.34.0"

#: vLLM's own default, for args that drop gpu_memory_utilization.
VLLM_MEMORY_UTILIZATION = 0.9

PROBE_TIMEOUT = 10
STARTUP_TIMEOUT = 1200.0
POLL_INTERVAL = 5.0

REMOVE_TIMEOUT = 120.0

WORKER_BASE_PORTS = {"prefill": 8100, "decode": 8200}
NIXL_SIDE_CHANNEL_BASE_PORT = 5600

#: Decode pulls the KV cache from prefill, or prefill pushes it. NixlConnector's transfer_mode pushes
#: too, but vLLM before 0.34 ignores it and pulls.
KV_CONNECTORS = {"nixl": "NixlConnector", "nixl-push": "NixlPushConnector"}
#: How long prefill holds a request's KV cache for decode to pull, up from vLLM's 30 s, which a
#: request waiting on a busy decode outlasts
PULL_KV_LEASE_S = 480

#: Where the NVIDIA driver keeps kernels it compiles for a GPU a library has no binary for, such as
#: vLLM's FlashAttention on Blackwell; kept on the host, so only the first container compiles them.
CONTAINER_CUDA_CACHE = "/root/.nv/ComputeCache"
#: The driver's largest allowed CUDA_CACHE_MAXSIZE.
CUDA_CACHE_MAX_BYTES = 4 * 1024**3

# The hook a vLLM container's Python imports to keep each rank on its own GPU's RDMA device
GPU_NIC_HOOK = Path(__file__).parent / "gpu_nic" / "mosaic_gpu_nic.py"
# Installs, in the Python that runs vllm (its script's #! line), the hook that keeps each rank on its GPU's RDMA
# device; without it the ranks share the worker's devices
GPU_NIC_HOOK_INSTALL = "{ $(sed -n '1s/^#!//p' \"$(command -v vllm)\") " + shlex.join([
    "-c",
    "import pathlib, sys, sysconfig; site = pathlib.Path(sysconfig.get_paths()['purelib']); "
    "(site / 'mosaic_gpu_nic.py').write_text(sys.argv[1]); "
    "(site / 'mosaic_gpu_nic.pth').write_text('import mosaic_gpu_nic\\n')",
    GPU_NIC_HOOK.read_text(),
]) + " || echo 'mosaic_gpu_nic: not installed, the ranks share the devices' >&2; }"  # fmt: skip

ROUTER_IMAGE = "vllm/vllm-router:v0.1.17"
#: Workers in each pool taken in turn, and no retries or circuit breaking, so a run measures the
#: workers rather than the routing and every failed request counts.
ROUTER_POLICY = "round_robin"
ROUTER_REQUEST_TIMEOUT = 7200
#: Each request holds three sockets; docker's soft limit of 1024 runs out at a few hundred in flight.
ROUTER_OPEN_FILES = 65536

NVIDIA_HINT = (
    "Check on the target that: nvidia-smi lists the GPUs (the NVIDIA driver is installed and loaded); "
    "docker is not the snap package (snap list docker), which cannot see the host's driver libraries; "
    "the NVIDIA Container Toolkit is installed and set up for docker (sudo nvidia-ctk runtime configure "
    "--runtime=docker && sudo systemctl restart docker); and docker run --rm --gpus all ubuntu nvidia-smi "
    "lists the GPUs."
)

AMD_HINT = (
    "Check on the target that: amd-smi lists the GPUs (the amdgpu driver is loaded); /dev/kfd and /dev/dri "
    "exist and this user is in the render and video groups; and docker run --rm --device /dev/kfd --device "
    "/dev/dri rocm/rocm-terminal rocminfo lists the GPUs."
)

PULL_PROGRESS = re.compile(
    r"(Run 'docker run --help'|Unable to find image|[\w.-]+: Pulling from|[0-9a-f]{12}: (Pull complete|Already exists"
    r"|Waiting|Download complete|Verifying Checksum|Pulling fs layer|Extracting|Downloading)|Digest: |Status: )"
)

IMAGE_DISK_PER_DOWNLOAD_BYTE = 3.5
#: Host memory left free for the OS, docker and vLLM's own processes beside what workers pin for CPU offload
HOST_MEMORY_KEPT_FREE = 16 * GIB
#: Where vLLM's OffloadingConnector keeps each worker's CPU cache: a tmpfs, half the memory by default
SHARED_MEMORY = "/dev/shm"
#: Of :data:`SHARED_MEMORY`, kept free for NCCL and vLLM's own queues: the containers share it (``--ipc host``)
SHARED_MEMORY_KEPT_FREE = 8 * GIB

WITH_HF_TOKEN = 'IFS= read -r HF_TOKEN; export HF_TOKEN; exec "$@"'


class VllmError(Exception):
    """vLLM cannot be started on the host. The message says why and what to do about it."""


#: The vLLM image built for each vendor's GPUs.
VLLM_IMAGES = {NVIDIA: VLLM_IMAGE, AMD: ROCM_VLLM_IMAGE}
#: The image for each vendor's GPUs when prefill pushes the KV cache or workers use a Mooncake store,
#: which need vLLM 0.34.
PUSH_VLLM_IMAGES = {NVIDIA: "vllm/vllm-openai:v0.34.0", AMD: ROCM_VLLM_IMAGE}


def default_image(vendor: GpuVendor, kv_transfer: str | None = None, offload: bool = False) -> str:
    """
    The vLLM image for *vendor*'s GPUs, one with NixlPushConnector when *kv_transfer* is nixl-push,
    and with MooncakeStoreConnector and OffloadingConnector when the workers *offload* their KV cache
    to a store or to host memory.
    """
    return (PUSH_VLLM_IMAGES if kv_transfer == "nixl-push" or offload else VLLM_IMAGES)[vendor]


#: What to check on the target when a vendor's GPUs cannot be used.
GPU_HINTS = {NVIDIA: NVIDIA_HINT, AMD: AMD_HINT}


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    memory_bytes: int


@dataclass(frozen=True)
class HostGpus:
    """The GPUs on a host, and the vendor whose tool listed them."""

    vendor: GpuVendor
    gpus: tuple[Gpu, ...]

    @property
    def memory(self) -> dict[int, int]:
        """Each GPU's memory in bytes, by index."""
        return {gpu.index: gpu.memory_bytes for gpu in self.gpus}

    @property
    def name(self) -> str:
        """The first GPU's name, as its vendor's tool prints it."""
        return self.gpus[0].name

    @property
    def container_env(self) -> dict[str, str]:
        """The environment a vLLM container needs on these GPUs, beyond what its image sets."""
        if self.vendor is AMD and any("radeon" in gpu.name.lower() for gpu in self.gpus):
            # The ROCm images set HSA_ENABLE_IPC_MODE_LEGACY=1, with which RCCL fails at TP > 1 on Radeon.
            return {"HSA_ENABLE_IPC_MODE_LEGACY": "0"}
        return {}


@dataclass(frozen=True)
class VllmWorker:
    """One vLLM server: the whole deployment when aggregated, else one prefill or decode worker."""

    role: str
    port: int | None
    gpus: tuple[int, ...]
    side_channel_port: int | None = None
    hostname: str = "localhost"
    #: Where the other nodes reach the worker, for a worker placed on a :class:`Node`; else None.
    address: str | None = None
    #: Where the store server reaches the worker, when not at *address*
    store_address: str | None = None
    #: The RDMA device next to each of the worker's GPUs, as UCX names them, for its KV cache and store traffic
    nics: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"http://{self.hostname}:{self.port}"

    def host_of(self, target: str) -> str:
        """The hostname of the machine the worker runs on: its node's, else *target*, the deployment's."""
        return self.hostname if self.address else target

    @property
    def router_url(self) -> str:
        """The worker's URL from the router: at its address, else from its own host, beside the router."""
        return f"http://{self.address or 'localhost'}:{self.port}"


@dataclass(frozen=True)
class Pool:
    """A disaggregated deployment's prefill or decode workers."""

    workers: int = 1
    tensor_parallel: int = 1


def _where(host: Host) -> str:
    return "this host" if host.local else str(host)


def serves(url: str) -> bool:
    """Whether an OpenAI-compatible server answers at *url*'s ``/v1/models``."""
    try:
        return requests.get(f"{url}/v1/models", timeout=PROBE_TIMEOUT).ok
    except requests.RequestException:
        return False


def _nvidia_gpus(host: Host) -> list[Gpu]:
    listed = host.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], timeout=30
    )
    if not listed.success:
        raise VllmError(listed.stderr or listed.stdout or f"exit status {listed.returncode}")
    gpus = []
    for line in listed.stdout.splitlines():
        index, name, mib = (part.strip() for part in (line.split(",") + ["", ""])[:3])
        if index.isdigit() and mib.isdigit():
            gpus.append(Gpu(int(index), name, int(mib) * 1024**2))
    return gpus


def _amd_gpus(host: Host) -> list[Gpu]:
    gpus = []
    try:
        entries = amd_smi_json(host, "static", "--asic", "--vram")
    except AmdSmiError as exc:
        raise VllmError(str(exc)) from exc
    for entry in entries:
        mib = smi_number((entry.get("vram") or {}).get("size"))
        if isinstance(entry.get("gpu"), int) and mib:
            name = (entry.get("asic") or {}).get("market_name") or "AMD GPU"
            gpus.append(Gpu(entry["gpu"], str(name), int(mib) * 1024**2))
    return gpus


_LISTERS = {NVIDIA.name: _nvidia_gpus, AMD.name: _amd_gpus}


def detect_gpus(host: Host) -> HostGpus:
    """
    The GPUs on *host*, from the first vendor in :data:`GPU_VENDORS` whose tool is installed and
    lists any. Raises :class:`VllmError` when none does, since docker's GPU runtime cannot give
    vLLM the GPUs either.
    """
    where = _where(host)
    installed = [vendor for vendor in GPU_VENDORS if host.which(vendor.tool)]
    if not installed:
        tools = " nor ".join(f"{vendor.tool} ({vendor.name})" for vendor in GPU_VENDORS)
        raise VllmError(f"No GPU driver found on {where}: neither {tools} is on PATH. Install the GPU driver.")
    problems = []
    for vendor in installed:
        try:
            gpus = _LISTERS[vendor.name](host)
        except VllmError as exc:
            problems.append(f"{vendor.tool} does not work on {where} ({exc}).")
            continue
        if gpus:
            return HostGpus(vendor, tuple(sorted(gpus, key=lambda gpu: gpu.index)))
        problems.append(f"{vendor.tool} works but lists no GPUs on {where}.")
    hints = " ".join(GPU_HINTS[vendor] for vendor in installed)
    raise VllmError(f"{' '.join(problems)} So docker cannot give vLLM the GPUs. {hints}")


def gpu_memory(host: Host) -> dict[int, int]:
    """Each GPU's memory in bytes, by index, on *host*, as :func:`detect_gpus` finds them."""
    return detect_gpus(host).memory


def aggregated_workers(port: int | None, tensor_parallel: int, hostname: str = "localhost") -> list[VllmWorker]:
    """One server on *port* and the first *tensor_parallel* GPUs."""
    return [VllmWorker("server", port, tuple(range(tensor_parallel)), hostname=hostname)]


def disaggregated_workers(prefill: Pool, decode: Pool, hostname: str = "localhost") -> list[VllmWorker]:
    """
    Each prefill then decode worker on its own port and the next ``tensor_parallel`` GPUs, with
    its own NIXL side channel.
    """
    workers: list[VllmWorker] = []
    next_gpu = 0
    for role, pool in (("prefill", prefill), ("decode", decode)):
        for index in range(pool.workers):
            gpus = tuple(range(next_gpu, next_gpu + pool.tensor_parallel))
            side_channel = NIXL_SIDE_CHANNEL_BASE_PORT + len(workers)
            workers.append(VllmWorker(role, WORKER_BASE_PORTS[role] + index, gpus, side_channel, hostname))
            next_gpu += pool.tensor_parallel
    return workers


@dataclass(frozen=True)
class Node:
    """
    A machine that disaggregated workers run on: *host* as ssh reaches it (HOST or USER@HOST), *address* where the
    other nodes reach it (the NIXL side channel, the KV transfers and the Mooncake store), and
    its *gpus*. *store_address*, if the store server is on another network, is where it reaches the machine.
    *nics*, if given, are the RDMA devices next to each GPU, by GPU index, as UCX names them (:func:`gpu_nics`).
    Raises :class:`VllmError` when they are not a device and port for each GPU.
    """

    host: str
    address: str
    gpus: int
    store_address: str | None = None
    nics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.nics and (len(self.nics) != self.gpus or not all(re.fullmatch(r"\S+:\d+", n) for n in self.nics)):
            raise VllmError(
                f"{self.host} lists {len(self.nics)} nics for {self.gpus} GPUs; give the RDMA device and port "
                "of each GPU, in order, such as mlx5_0:1"
            )


def placed_workers(roles: dict[str, tuple[Pool, list[Node]]]) -> list[VllmWorker]:
    """
    Each prefill then decode worker of *roles* (``{role: (pool, nodes)}``), spread over its role's
    nodes in turn: on the one with ``tensor_parallel`` GPUs still free that has the fewest of the
    role's workers, the first in order on a tie, the next GPUs there in order, with its own port and
    NIXL side channel. Raises :class:`VllmError` when a role's nodes run out of GPUs.
    """
    used: dict[str, int] = {}
    workers: list[VllmWorker] = []
    for role in ("prefill", "decode"):
        pool, nodes = roles[role]
        placed = dict.fromkeys((n.host for n in nodes), 0)
        for index in range(pool.workers):
            free = [n for n in nodes if n.gpus - used.get(n.host, 0) >= pool.tensor_parallel]
            node = min(free, key=lambda n: placed[n.host], default=None)
            if node is None:
                hosts = ", ".join(n.host for n in nodes)
                raise VllmError(
                    f"{pool.workers} {role} workers at TP={pool.tensor_parallel} do not fit the GPUs left on {hosts}"
                )
            start = used.get(node.host, 0)
            used[node.host] = start + pool.tensor_parallel
            placed[node.host] += 1
            side_channel = NIXL_SIDE_CHANNEL_BASE_PORT + len(workers)
            gpus = tuple(range(start, start + pool.tensor_parallel))
            port = WORKER_BASE_PORTS[role] + index
            hostname = Host(node.host).hostname
            nics = tuple(node.nics[gpu] for gpu in gpus) if node.nics else ()
            workers.append(VllmWorker(role, port, gpus, side_channel, hostname, node.address, node.store_address, nics))
    return workers


def needed_gpus(workers: list[VllmWorker]) -> list[int]:
    return sorted({gpu for worker in workers for gpu in worker.gpus})


def ipv4_addresses(host: Host) -> list[tuple[str, ipaddress.IPv4Interface]]:
    """*host*'s IPv4 addresses with their networks, each with its interface's name, in ``ip``'s order."""
    found = []
    for line in host.run(["ip", "-o", "-4", "addr", "show"]).stdout.splitlines():
        fields = line.split()
        try:
            found.append((fields[1], ipaddress.IPv4Interface(fields[3])))
        except IndexError, ValueError:
            continue
    return found


def network_interface(host: Host, address: str) -> str | None:
    """The network interface that has *address* on *host*, or None when none has it."""
    return next((name for name, interface in ipv4_addresses(host) if str(interface.ip) == address), None)


#: Each RDMA device and port of the interface ``$1``, or of the interface under it (a VLAN or a bond), as UCX names them
_RDMA_PORTS_OF = (
    'for d in /sys/class/net/"$1"/device/infiniband/* /sys/class/net/"$1"/lower_*/device/infiniband/*; do '
    '[ -e "$d" ] || continue; for p in "$d"/ports/*; do echo "${d##*/}:${p##*/}"; done; done'
)


def rdma_device(host: Host, address: str) -> str | None:
    """
    The RDMA device and port of the interface that has *address* on *host*, or of the interface
    under it (a VLAN or a bond), as UCX names them (``mlx5_0:1``); None when it has none.
    """
    if not (interface := network_interface(host, address)):
        return None
    ports = host.shell(_RDMA_PORTS_OF, interface).stdout.split()
    return ports[0] if ports else None


#: Each RDMA device with its network interfaces and those over them (a VLAN or a bond), one "device interface" line each
_RDMA_INTERFACES = (
    'for n in /sys/class/infiniband/*/device/net/*; do [ -e "$n" ] || continue; d=${n%/device/net/*}; '
    'echo "${d##*/} ${n##*/}"; for u in "$n"/upper_*; do [ -e "$u" ] && echo "${d##*/} ${u##*/upper_}"; done; done'
)

#: ``nvidia-smi topo -m``'s links from a GPU to a NIC, nearest first: on the same PCIe switch, through
#: several switches, through the CPU's host bridge, within its NUMA node, across NUMA nodes
_PCIE_LINKS = ("PIX", "PXB", "PHB", "NODE", "SYS")


def gpu_nics(host: Host) -> tuple[str, ...]:
    """
    The RDMA device next to each NVIDIA GPU on *host*, by GPU index, with its port as UCX names it
    (``mlx5_0:1``): of the fastest devices with a link up (:func:`rdma_ports`), the nearest in
    ``nvidia-smi topo -m``, on a tie the one the fewest GPUs before it took, then the first. Empty
    when *host* has no such device or no NVIDIA GPU, or a GPU has none.
    """
    ports = rdma_ports(host)
    if not ports:
        return ()
    found = host.run(["nvidia-smi", "topo", "-m"])
    if not found.success:
        return ()
    text = re.sub(r"\x1b\[[0-9;]*m", "", found.stdout)
    legend = dict(re.findall(r"^\s*(NIC\d+):\s*(\S+)\s*$", text, re.MULTILINE))
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if not rows:
        return ()
    columns = [name for name in rows[0] if re.fullmatch(r"(GPU|NIC)\d+", name)]
    taken: Counter[str] = Counter()
    nics = []
    for row in rows[1:]:
        if not re.fullmatch(r"GPU\d+", row[0]):
            continue
        # How near each device is: its link's place in _PCIE_LINKS
        near = {
            legend[column]: _PCIE_LINKS.index(link)
            for column, link in zip(columns, row[1:], strict=False)
            if legend.get(column) in ports and link in _PCIE_LINKS
        }
        if not near:
            return ()
        nic = min(near, key=lambda d: (near[d], taken[d]))
        taken[nic] += 1
        nics.append(ports[nic])
    return tuple(nics)


#: Each RDMA device with a port on InfiniBand, one a line: it reaches other machines without an IP address
_INFINIBAND_DEVICES = (
    'for d in /sys/class/infiniband/*; do grep -qsx InfiniBand "$d"/ports/*/link_layer && echo "${d##*/}"; done'
)


def rdma_devices_on(host: Host, address: str | None = None) -> list[str]:
    """
    *host*'s RDMA devices whose interface has an address on the network of *address* there, or,
    without *address*, an address on any network, and those on InfiniBand, which need none.
    """
    interfaces = ipv4_addresses(host)
    infiniband: list[str] = []
    if address is None:
        on = {name for name, _ in interfaces}
        infiniband = host.shell(_INFINIBAND_DEVICES).stdout.split()
    else:
        network = next((i.network for _, i in interfaces if str(i.ip) == address), None)
        if network is None:
            return []
        on = {name for name, i in interfaces if i.ip in network}
    pairs = (line.split() for line in host.shell(_RDMA_INTERFACES).stdout.splitlines())
    return [device for device, interface in pairs if interface in on] + infiniband


def hf_cache(host: Host, local_hf_home: str | None = None) -> str:
    """
    The Hugging Face cache vLLM's container mounts: *local_hf_home* or ``~/.cache/huggingface``
    on this machine; on a remote host, its own ``HF_HOME`` or ``~/.cache/huggingface``.
    """
    if host.local:
        return str(Path(local_hf_home or "~/.cache/huggingface").expanduser())
    return host.getenv("HF_HOME") or f"{host.home}/.cache/huggingface"


def cuda_cache(host: Host) -> str:
    """The CUDA compile cache vLLM's containers mount on NVIDIA GPUs: ``~/.cache/vllm-cuda`` on *host*."""
    if host.local:
        return str(Path("~/.cache/vllm-cuda").expanduser())
    return f"{host.home}/.cache/vllm-cuda"


def check_docker(host: Host) -> None:
    """Raise :class:`VllmError` when docker does not work for this user on *host*."""
    info = host.run(docker_argv("info", "--format", "{{.ServerVersion}}"))
    if not info.success:
        problem = (info.stderr or info.stdout or f"exit status {info.returncode}").splitlines()[-1]
        raise VllmError(
            f"docker does not work for this user on {_where(host)} ({problem}). Install docker there, and add "
            "the user to the docker group (sudo usermod -aG docker <user>, then log in again)."
        )


def _image_download_bytes(host: Host, image: str) -> int | None:
    """The compressed size of *image*'s layers for *host*, from its registry; None if unknown."""
    inspected = host.run(docker_argv("manifest", "inspect", "--verbose", image), timeout=120)
    try:
        manifests = json.loads(inspected.stdout) if inspected.success else None
    except ValueError:
        return None
    if isinstance(manifests, list):
        arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(host.machine, host.machine)
        manifests = next(
            (m for m in manifests if m["Descriptor"].get("platform", {}).get("architecture") == arch), None
        )
    if not manifests:
        return None
    layers = (manifests.get("OCIManifest") or manifests.get("SchemaV2Manifest") or {}).get("layers") or []
    return sum(layer.get("size", 0) for layer in layers)


def _image_store(host: Host) -> str:
    """Where docker keeps pulled images on *host*: containerd's root under its snapshotter, else docker's."""
    info = host.run(docker_argv("info", "--format", "{{.DockerRootDir}}|{{json .DriverStatus}}"))
    root, _, status = info.stdout.partition("|")
    containerd = "/var/lib/containerd"
    return containerd if "io.containerd.snapshotter" in status and host.is_dir(containerd) else root or "/"


def check_image_fits(host: Host, image: str = VLLM_IMAGE) -> None:
    """Raise :class:`VllmError` before a pull of *image* that *host*'s disk has no room for."""
    if host.run(docker_argv("image", "inspect", image)).success:
        return
    download = _image_download_bytes(host, image)
    if not download:
        return
    store = _image_store(host)
    free = host.free_bytes(store)
    if free is None:
        return
    needed = download * IMAGE_DISK_PER_DOWNLOAD_BYTE
    if free < needed:
        raise VllmError(
            f"{image} is not pulled yet and needs about {needed / 1e9:.0f} GB under {store} on {_where(host)} "
            f"({download / 1e9:.1f} GB to download, unpacked beside it), but only {free / 1e9:.0f} GB is "
            "free. Free up space there and run again."
        )


def check_cpu_offload_fits(host: Host, needed: int, what: str) -> None:
    """
    Raise :class:`VllmError` when *needed* bytes of CPU offload cache for *what* would leave less than
    :data:`HOST_MEMORY_KEPT_FREE` of *host*'s available memory free, or less than
    :data:`SHARED_MEMORY_KEPT_FREE` of :data:`SHARED_MEMORY`, where vLLM keeps the cache. A figure
    that is unknown is not checked.
    """
    found = host.run(["awk", "/MemAvailable/ {print $2}", "/proc/meminfo"]).stdout.strip()
    available = int(found) * 1024 if found.isdigit() else None
    limits = (
        (available, HOST_MEMORY_KEPT_FREE, "of host memory", "free memory there"),
        (host.free_bytes(SHARED_MEMORY), SHARED_MEMORY_KEPT_FREE, f"in {SHARED_MEMORY}", f"enlarge {SHARED_MEMORY}"),
    )
    for free, kept, where, remedy in limits:
        if free is not None and needed > free - kept:
            raise VllmError(
                f"{what} needs {needed / GIB:,.0f} GiB {where} on {_where(host)}, but only {free / GIB:,.0f} GiB "
                f"is free there, and {kept / GIB:.0f} GiB is kept free for the rest. Lower it, or {remedy}, "
                "and run again."
            )


def link_speeds(host: Host, names: list[str]) -> dict[str, int]:
    """The link speed of each of *host*'s network interfaces *names*, in Mb/s; those of unknown speed are left out."""
    if not names:
        return {}
    paths = {f"/sys/class/net/{name}/speed": name for name in names}
    found = {}
    for line in host.run(["grep", "-sH", ".", *paths]).stdout.splitlines():
        path, _, speed = line.partition(":")
        if speed.isdigit() and int(speed) > 0:
            found[paths[path]] = int(speed)
    return found


def check_model_fits(
    host: Host,
    model: str,
    workers: list[VllmWorker],
    args: dict[str, Any],
    cache: str,
    memory: dict[int, int],
    *,
    configured_args: dict[str, Any],
    min_context: int,
    source: str,
    hf_token: str | None = None,
) -> str:
    """
    Raise :class:`VllmError` when *model* cannot run on *host* with *args*: the RoPE override in
    *configured_args* (the flags as written in *source*) does not suit it or leaves it short of
    *min_context*, its download does not fit *cache*'s disk, or a worker's GPUs cannot hold its
    weights and the KV cache of one ``max_model_len`` request. Returns a line saying what fits;
    a model whose size cannot be found out is not checked.
    """
    footprint = model_footprint(model, cache, token=hf_token, host=host)
    if footprint is None:
        return f"Could not size {model} from Hugging Face or {cache}; vLLM will report if it does not fit"
    if problem := rope_override_problem(
        footprint, configured_args, args.get("max_model_len"), min_context=min_context, profile=source
    ):
        raise VllmError(problem)
    free = host.free_bytes(cache)
    if free is not None and (problem := disk_shortfall(footprint, cache, free)):
        raise VllmError(problem)
    max_model_len = args.get("max_model_len") or (footprint.config.get("text_config") or footprint.config).get(
        "max_position_embeddings"
    )
    try:
        overhead = gpu_overhead_bytes()
    except ValueError as exc:
        raise VllmError(str(exc)) from exc
    for worker in workers if max_model_len else []:
        problem = gpu_shortfall(
            footprint,
            gpu_bytes=min(memory[gpu] for gpu in worker.gpus),
            tensor_parallel=len(worker.gpus),
            memory_utilization=float(args.get("gpu_memory_utilization") or VLLM_MEMORY_UTILIZATION),
            max_model_len=int(max_model_len),
            kv_cache_dtype=args.get("kv_cache_dtype"),
            overhead_bytes=overhead,
            worker=f"GPU {', '.join(map(str, worker.gpus))} ({worker.role})",
        )
        if problem:
            raise VllmError(problem)
    fits = f"fits {_where(host)}" if max_model_len else "fits the disk (GPU memory not checked: no max_model_len)"
    return (
        f"{model}: {footprint.weight_bytes / 1e9:.1f} GB of weights, "
        f"{footprint.missing_bytes / 1e9:.1f} GB still to download; {fits}"
    )


def gpu_flags(vendor: GpuVendor, gpus: tuple[int, ...]) -> list[str]:
    """The ``docker run`` flags that give a container *gpus*: the NVIDIA runtime's, or ROCm's devices."""
    devices = ",".join(map(str, gpus))
    if vendor is AMD:
        return [
            "--device", "/dev/kfd",
            "--device", "/dev/dri",
            "--group-add", "video",
            "--security-opt", "seccomp=unconfined",
            # ROCm IPC fails (hipIpcGetMemHandle) between containers whose pids collide, so share the host's.
            "--pid", "host",
            "--env", f"HIP_VISIBLE_DEVICES={devices}",
        ]  # fmt: skip
    return ["--gpus", f'"device={devices}"']


class VllmDeployment:
    """
    vLLM containers on *host* serving *model* at *url*: *workers* from :func:`aggregated_workers`
    or :func:`disaggregated_workers`, the latter behind vLLM Router on *url*'s port. *args* are the
    ``vllm serve`` flags beyond model, port and tensor parallelism, as ``{flag_name: value}``; a
    mapping goes as JSON. *env* is set in each vLLM container, over the image's own. On NVIDIA
    GPUs the containers share *cuda_cache_dir* (default :func:`cuda_cache`) on the host for the
    kernels the driver compiles. With *store*, a Mooncake master is started first, on the store's
    server if it has one (beside the client holding its memory), and the workers that use it pool
    their KV cache there. With *cpu_offload* instead, the prefill workers, or the server when
    aggregated, each offload their KV cache to that many bytes of pinned host memory (vLLM's
    OffloadingConnector). Containers are named after *name* and their logs saved to *log_dir*.

    *kv_transfer* says who moves the KV cache from prefill to decode: ``nixl-push``, the default, has
    prefill push it; ``nixl`` has decode pull it. When prefill pushes, :meth:`start` runs *image* with the NIXL push
    heartbeat patch and, if *router_image* is :data:`ROUTER_IMAGE`, the router with the learning-turn
    patch (see :mod:`.push_patches`); a *router_image* of its own runs as it is.

    Workers placed on other nodes (:func:`placed_workers`) run on *hosts*, by their hostname; the
    router and the store's master stay on *host*, which the other nodes reach at *address*.

    :meth:`start` starts them and waits until *url* answers; :meth:`stop` removes them. Used as
    a context manager it does both, removing what it started if the start fails.
    """

    def __init__(
        self,
        host: Host,
        model: str,
        workers: list[VllmWorker],
        url: str,
        *,
        log_dir: Path,
        args: dict[str, Any] | None = None,
        kv_transfer: str = "nixl-push",
        vendor: GpuVendor = NVIDIA,
        image: str | None = None,
        env: dict[str, Any] | None = None,
        router_image: str = ROUTER_IMAGE,
        cache: str | None = None,
        hf_token: str | None = None,
        cuda_cache_dir: str | None = None,
        name: str = "vllm",
        startup_timeout: float = STARTUP_TIMEOUT,
        store: MooncakeStore | None = None,
        cpu_offload: int | None = None,
        hosts: Sequence[Host] = (),
        address: str | None = None,
    ) -> None:
        self.host = host
        self.hosts = {other.hostname: other for other in hosts} | {host.hostname: host}
        self.address = address
        self.model = model
        self.workers = workers
        self.url = url
        self.log_dir = log_dir
        self.args = args or {}
        self.kv_transfer = kv_transfer
        self.vendor = vendor
        self.image = image or default_image(
            vendor, kv_transfer if self.disaggregated else None, bool(store or cpu_offload)
        )
        self.env = env or {}
        self.router_image = router_image
        self.cache = cache or hf_cache(host)
        self.cuda_cache_dir = cuda_cache_dir or cuda_cache(host)
        self.hf_token = hf_token
        self.name = name
        self.startup_timeout = startup_timeout
        self.store = store
        self.cpu_offload = cpu_offload
        self.worker_containers: list[str] = []
        self.containers: list[str] = []
        self._container_hosts: dict[str, Host] = {}

    @property
    def disaggregated(self) -> bool:
        return any(worker.role != "server" for worker in self.workers)

    def __enter__(self) -> VllmDeployment:
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def start(self) -> None:
        """Start the containers and wait until each answers. Raises :class:`VllmError` if one cannot."""
        port = urlparse(self.url).port
        if port is None:
            raise VllmError(f"no server answering at {self.url}/v1/models, and it has no port to start one on")
        self._check_layout()
        # RDMA devices are found once a host or address, before anything starts: on another node they take ssh calls
        rdma_of: dict[tuple[str, str], str | None] = {}
        on_network: dict[tuple[str, str | None], list[str]] = {}
        kv_rdma = [self._kv_rdma(worker, rdma_of, on_network) for worker in self.workers]
        self._prepare_images()
        if self.store:
            self._start_store(self.store)
        # Each host's flags are found once: on another node they take ssh calls
        shared: dict[str, list[str]] = {}
        for worker, rdma in zip(self.workers, kv_rdma, strict=True):
            self._start_worker(worker, rdma, shared, rdma_of, on_network)
        for name, worker in zip(self.worker_containers, self.workers, strict=True):
            self._wait_until_serving(name, worker.url, worker.gpus)
        if self.disaggregated:
            self._start_router(port)

    def _check_layout(self) -> None:
        """Check the deployment before anything starts. Raises :class:`VllmError` if it cannot."""
        if self.disaggregated and self.kv_transfer not in KV_CONNECTORS:
            raise VllmError(f"kv_transfer {self.kv_transfer!r} is not one of {', '.join(KV_CONNECTORS)}")
        if self.store and self.cpu_offload:
            raise VllmError("a deployment uses a Mooncake store or CPU offload, not both")
        if self.store and self.store.host:
            if not self.store.address:
                raise VllmError(f"the Mooncake store's server {self.store.host} needs the address workers reach it at")
            if any(offloads(w.role) and not w.address for w in self.workers):
                raise VllmError(
                    f"workers using the Mooncake store's server {self.store.host} need addresses it reaches them at: "
                    "place them on nodes"
                )
        if self.store and not self.store.host and self.address is None and any(w.address for w in self.workers):
            raise VllmError(f"workers on other nodes need {self.host}'s address to reach the Mooncake store's master")

    def _prepare_images(self) -> None:
        """Build the patched images a NIXL push deployment runs. Raises :class:`VllmError` if one cannot be."""
        if not (self.disaggregated and self.kv_transfer == "nixl-push"):
            return
        # The patched image runs on every host with a worker, and on this one for the store's master.
        hosts = {host.hostname: host for host in (self.host, *map(self.worker_host, self.workers))}
        base = self.image
        try:
            for host in hosts.values():
                self.image = push_heartbeat_image(host, base)
            if self.router_image == ROUTER_IMAGE:
                self.router_image = push_router_image(self.host, self.router_image)
        except PushPatchError as exc:
            raise VllmError(str(exc)) from exc

    def _start_worker(
        self,
        worker: VllmWorker,
        rdma: tuple[str, ...],
        shared: dict[str, list[str]],
        rdma_of: dict[tuple[str, str], str | None],
        on_network: dict[tuple[str, str | None], list[str]],
    ) -> None:
        """Start one worker's container, without waiting for it to answer."""
        host = self.worker_host(worker)
        argv = self._worker_argv(worker)
        if host.hostname not in shared:
            shared[host.hostname] = self._shared_flags(host)
        ucx_rdma = ",".join(rdma) or None
        flags = [
            *gpu_flags(self.vendor, worker.gpus),
            *shared[host.hostname],
            *self._node_env(worker, ucx_rdma, host),
        ]
        store = self.store if self.store and offloads(worker.role) else None
        if store:
            flags += [flag for key, value in store.worker_env().items() for flag in ("--env", f"{key}={value}")]
        if ucx_rdma or (store and store.worker_flags()):
            flags += RDMA_FLAGS
        # With a usable device for each GPU, each rank sends its KV cache over its GPU's alone
        hook = ""
        if ucx_rdma and worker.nics:
            flags += ["--env", f"MOSAIC_GPU_NICS={','.join(worker.nics)}"]
            hook = f"{GPU_NIC_HOOK_INSTALL} && "
        if self.disaggregated:
            flags += ["--env", f"VLLM_NIXL_SIDE_CHANNEL_PORT={worker.side_channel_port}"]
        name = unique_container_name(self.name if worker.role == "server" else f"{self.name}-{worker.role}")
        self.worker_containers.append(name)
        # mosaic-vllm's own entrypoint, made explicit for images without it, such as ROCm's.
        flags += ["--entrypoint", "/bin/bash"]
        command = shlex.join(argv)
        if store:
            # The store's traffic leaves from the worker's address on the store server's network, over one
            # device, its first GPU's: Mooncake opens a client for each GPU, and over several devices transfers fail
            local = worker.store_address or worker.address
            rdma_device = next(iter(self._rdma_from(rdma_of, on_network, host, worker.nics, local)), None)
            command = store.worker_command(
                argv, master=self.address if worker.address else None, local=local, rdma=rdma_device
            )
        self._run_container(name, flags, self.image, ["-c", hook + command], host)

    def _worker_argv(self, worker: VllmWorker) -> list[str]:
        """The worker's ``vllm serve`` command line: the model, its port and GPUs, the profile's flags."""
        argv = [
            "vllm", "serve", self.model,
            "--port", str(worker.port),
            "--tensor-parallel-size", str(len(worker.gpus)),
            *benchmark_option_argv(
                {key: json.dumps(value) if isinstance(value, dict) else value for key, value in self.args.items()}
            ),
        ]  # fmt: skip
        if transfer := self._kv_transfer_config(worker):
            argv += ["--kv-transfer-config", json.dumps(transfer)]
        return argv

    def _kv_transfer_config(self, worker: VllmWorker) -> dict[str, Any] | None:
        """The worker's ``--kv-transfer-config``: its P/D connector, wrapped by the store's or CPU offload's."""
        transfer = (
            {"kv_connector": KV_CONNECTORS[self.kv_transfer], "kv_role": "kv_both"} if self.disaggregated else None
        )
        if transfer and self.kv_transfer == "nixl":
            transfer["kv_connector_extra_config"] = {"kv_lease_duration": PULL_KV_LEASE_S}
        if self.store and offloads(worker.role):
            return self.store.transfer_config(transfer)
        if self.cpu_offload and offloads(worker.role):
            return cpu_offload_config(transfer, self.cpu_offload)
        return transfer

    def _start_router(self, port: int) -> None:
        """Start the router in front of the prefill and decode workers, and wait until it answers."""
        check_image_fits(self.host, self.router_image)
        router = unique_container_name(f"{self.name}-router")
        command = [
            "vllm-router", "--vllm-pd-disaggregation",
            *(arg for w in self.workers if w.role == "prefill" for arg in ("--prefill", w.router_url)),
            *(arg for w in self.workers if w.role == "decode" for arg in ("--decode", w.router_url)),
            "--host", "0.0.0.0",
            "--port", str(port),
            "--policy", ROUTER_POLICY,
            "--request-timeout-secs", str(ROUTER_REQUEST_TIMEOUT),
            "--disable-retries",
            "--disable-circuit-breaker",
        ]  # fmt: skip
        flags = ["--network", "host", "--ulimit", f"nofile={ROUTER_OPEN_FILES}:{ROUTER_OPEN_FILES}"]
        self._run_container(router, flags, self.router_image, command)
        self._wait_until_serving(router, self.url)

    def _kv_rdma(
        self,
        worker: VllmWorker,
        rdma_of: dict[tuple[str, str], str | None],
        on_network: dict[tuple[str, str | None], list[str]],
    ) -> tuple[str, ...]:
        """
        The RDMA devices *worker*'s KV cache goes over (:meth:`_rdma_from`, routed): its GPUs' devices,
        else its address's; none when env picks UCX's devices. Raises :class:`VllmError` when its
        machine lists nics and not each of them is usable, as its ranks would then share one.
        """
        if "UCX_NET_DEVICES" in self.env:
            return ()
        host = self.worker_host(worker)
        rdma = self._rdma_from(rdma_of, on_network, host, worker.nics, worker.address, routed=True)
        missing = [nic for nic in dict.fromkeys(worker.nics) if nic not in rdma]
        if rdma and missing:
            raise VllmError(
                f"{host.hostname}: GPU devices {', '.join(missing)} of the {worker.role} worker have no IPv4 address "
                "and no InfiniBand port; give them one, or drop the machine's nics from the profile"
            )
        return rdma

    def _rdma_from(
        self,
        rdma_of: dict[tuple[str, str], str | None],
        on_network: dict[tuple[str, str | None], list[str]],
        host: Host,
        nics: tuple[str, ...],
        local: str | None,
        routed: bool = False,
    ) -> tuple[str, ...]:
        """
        The RDMA devices a worker's traffic leaves on from *local*, its address on *host*: those of
        its GPUs' *nics* on that address's network, or with *routed* on any network (as with one
        network for each rail, routed to each other), else the address's own; none when the address
        has none. The lookups are kept in *rdma_of* and *on_network*, by host and address: on another node
        they take ssh calls.
        """
        if not local:
            return ()
        key = (host.hostname, local)
        if key not in rdma_of:
            rdma_of[key] = rdma_device(host, local)
        own = (rdma_of[key],) if rdma_of[key] else ()
        if not (own and nics):
            return own
        address = None if routed else local
        network = (host.hostname, address)
        if network not in on_network:
            on_network[network] = rdma_devices_on(host, address)
        return tuple(dict.fromkeys(nic for nic in nics if nic.partition(":")[0] in on_network[network])) or own

    def _start_store(self, store: MooncakeStore) -> None:
        """
        Start *store*'s master, and wait until it answers: on this host, in the vLLM image; else on
        the store's server, in an image with the Mooncake of the vLLM image, beside a client that
        mounts the store's memory, waiting until the master counts it.
        """
        metrics = store.metrics_url(self.host.hostname)
        if master_capacity(metrics) is not None:
            raise VllmError(
                f"a Mooncake master already answers at {metrics}; stop it, start vLLM without a store, "
                "or give serving.mooncake_store other ports"
            )
        host, image = self.host, self.image
        if store.host:
            host = self.hosts.get(Host(store.host).hostname) or Host(store.host)
            try:
                version = mooncake_version(self.worker_host(self.workers[0]), self.image, int(self.startup_timeout))
                image = store_server_image(host, version)
            except ImageBuildError as exc:
                raise VllmError(str(exc)) from exc
        name = unique_container_name(f"{self.name}-mooncake-master")
        program, *options = store.master_command()
        self._run_container(name, ["--network", "host", "--entrypoint", program], image, options, host)
        self._wait_for_master(name, metrics, lambda capacity: capacity is not None, "does not answer")
        if not store.host:
            return
        rdma = rdma_device(host, store.address) if store.protocol == "rdma" else None
        client = unique_container_name(f"{self.name}-mooncake-store")
        program, *options = store.client_command(rdma)
        flags = ["--network", "host", *store.worker_flags(), "--entrypoint", program]
        self._run_container(client, flags, image, options, host)
        self._wait_for_master(client, metrics, lambda capacity: bool(capacity), "counts no memory from its client")

    def _wait_for_master(self, name: str, metrics: str, ready: Callable[[int | None], bool], failure: str) -> None:
        """Wait until the master's capacity at *metrics* is *ready* or container *name* stops, else fail."""
        last: list[int | None] = [None]

        def done() -> bool:
            last[0] = master_capacity(metrics)
            return ready(last[0]) or not self._running(name)

        poll_until(done, timeout=60, interval=1)
        if not ready(last[0]):
            raise VllmError(f"the Mooncake master at {metrics} {failure}; the log of {name} is {self._save_log(name)}")

    def worker_host(self, worker: VllmWorker) -> Host:
        """The host *worker* runs on: its node's, else the deployment's."""
        return self.hosts.get(worker.hostname, self.host)

    def _shared_flags(self, host: Host) -> list[str]:
        """The ``docker run`` flags every vLLM container on *host* gets."""
        local = host is self.host
        return [
            "--ipc", "host",
            "--network", "host",
            "--volume", f"{self.cache if local else hf_cache(host)}:/root/.cache/huggingface",
            *(["--env", "HF_TOKEN"] if self.hf_token else []),
            *self._cuda_cache_flags(host, self.cuda_cache_dir if local else cuda_cache(host)),
            *(flag for key, value in self.env.items() for flag in ("--env", f"{key}={value}")),
        ]  # fmt: skip

    def _node_env(self, worker: VllmWorker, rdma: str | None, host: Host) -> list[str]:
        """
        The ``docker run`` env flags that make a worker placed on a node reachable at its address:
        NIXL's side channel and vLLM's own address there, and, unless *env* picks UCX's devices, its
        KV cache transfers on *rdma*, its GPUs' or its address's RDMA devices on *host*, else over
        TCP on the address's interface.
        """
        if not worker.address:
            return []
        env = {"VLLM_NIXL_SIDE_CHANNEL_HOST": worker.address, "VLLM_HOST_IP": worker.address}
        if "UCX_NET_DEVICES" not in self.env:
            if rdma:
                env["UCX_NET_DEVICES"] = rdma
            elif interface := network_interface(host, worker.address):
                env["UCX_NET_DEVICES"] = interface
        return [flag for key, value in env.items() for flag in ("--env", f"{key}={value}")]

    def _cuda_cache_flags(self, host: Host, directory: str) -> list[str]:
        """The ``docker run`` flags that mount *host*'s CUDA compile cache, made first so the host user owns it."""
        if self.vendor != NVIDIA:
            return []
        host.run(["mkdir", "-p", directory])
        return [
            "--volume", f"{directory}:{CONTAINER_CUDA_CACHE}",
            "--env", f"CUDA_CACHE_MAXSIZE={CUDA_CACHE_MAX_BYTES}",
        ]  # fmt: skip

    def worker_logs(self) -> list[str]:
        """Each vLLM server's log so far, in the order of *workers*."""
        return [self._log(name) for name in self.worker_containers]

    def save_logs(self) -> list[Path]:
        """Write each container's log to ``<log_dir>/<container>.log``."""
        return [self._save_log(name) for name in self.containers]

    def stop(self) -> None:
        """
        Remove every container this deployment started. One that is still dying after
        :data:`REMOVE_TIMEOUT`, such as a worker that unpins a store's memory, is tried again once the
        others are removed, and named in a warning if it is still there.
        """
        left = self.containers
        for _ in range(2):
            left = [name for name in left if not self._remove(name)]
        if left:
            _log.warning(
                "Could not remove %s; remove it with docker rm --force",
                ", ".join(f"{name} on {_where(self._container_host(name))}" for name in left),
            )
        self.containers.clear()
        self.worker_containers.clear()
        self._container_hosts.clear()

    def _remove(self, name: str) -> bool:
        return force_remove_container(name, host=self._container_host(name), timeout=REMOVE_TIMEOUT)

    def _container_host(self, name: str) -> Host:
        return self._container_hosts.get(name, self.host)

    def _run_container(
        self, name: str, flags: list[str], image: str, command: list[str], host: Host | None = None
    ) -> None:
        host = host or self.host
        run = docker_argv("run", "--detach", *flags, "--name", name, *label_args(name), image, *command)
        _log.info("Starting %s as %s on %s: %s", image, name, _where(host), " ".join(command))
        self.containers.append(name)
        self._container_hosts[name] = host
        if self.hf_token:
            started = host.shell(
                WITH_HF_TOKEN, *run, timeout=int(self.startup_timeout), stdin_data=self.hf_token + "\n"
            )
        else:
            started = host.run(run, timeout=int(self.startup_timeout))
        if not started.success:
            output = (started.stderr or started.stdout).splitlines()
            error = "\n".join(line for line in output if line.strip() and not PULL_PROGRESS.match(line))
            known = "nvidia-container" in error or "/dev/kfd" in error or "/dev/dri" in error
            hint = f"\n{GPU_HINTS[self.vendor]}" if known else ""
            raise VllmError(f"docker could not start {name}: {error}{hint}")

    def _running(self, name: str) -> bool:
        inspected = self._container_host(name).run(docker_argv("inspect", "--format", "{{.State.Running}}", name))
        return inspected.stdout == "true"

    def _log(self, name: str) -> str:
        logs = self._container_host(name).run(docker_argv("logs", name), timeout=300)
        return "\n".join(part for part in (logs.stdout, logs.stderr) if part)

    def _save_log(self, name: str) -> Path:
        path = self.log_dir / f"{name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._log(name), encoding="utf-8")
        return path

    def _answers_on_host(self, host: Host, url: str) -> bool:
        """Whether *url*'s port answers on a remote *host* itself, when this machine cannot reach it."""
        if host.local:
            return False
        probe = f"http://localhost:{urlparse(url).port}/v1/models"
        return host.run(["curl", "--silent", "--fail", "--max-time", "10", "--output", "/dev/null", probe]).success

    def _kv_cache_advice(self, host: Host, log: str, gpus: tuple[int, ...]) -> str | None:
        """:func:`kv_cache_advice` for a worker on *host*'s *gpus* whose *log* ends in vLLM refusing to start."""
        if not gpus or "KV cache is needed" not in log:
            return None
        try:
            memory = gpu_memory(host)
            overhead = gpu_overhead_bytes()
        except VllmError, ValueError:
            return None
        if any(gpu not in memory for gpu in gpus):
            return None
        return kv_cache_advice(
            log,
            gpu_bytes=min(memory[gpu] for gpu in gpus),
            memory_utilization=float(self.args.get("gpu_memory_utilization") or VLLM_MEMORY_UTILIZATION),
            overhead_bytes=overhead,
        )

    def _wait_until_serving(self, name: str, url: str, gpus: tuple[int, ...] = ()) -> None:
        poll_until(lambda: serves(url) or not self._running(name), timeout=self.startup_timeout, interval=POLL_INTERVAL)
        if serves(url):
            return
        state = "exited" if not self._running(name) else f"did not answer in {self.startup_timeout:g}s"
        host = self._container_host(name)
        if self._answers_on_host(host, url):
            state = (
                f"answers on {host} but not from this machine at {url}: open its port in the host's "
                "firewall, or run the test on that host"
            )
        log = self._save_log(name)
        text = log.read_text(encoding="utf-8")
        if advice := self._kv_cache_advice(host, text, gpus):
            raise VllmError(f"{name} {state}; its log is {log}.\n{advice}")
        tail = "\n".join(text.splitlines()[-20:])
        raise VllmError(f"{name} {state}; its log is {log}:\n{tail}")
