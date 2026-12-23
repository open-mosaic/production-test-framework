# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
The KV connectors a vLLM worker can run beside the one that moves the KV cache from prefill to
decode: a MultiConnector nests them, and vLLM's OffloadingConnector keeps KV cache in host memory.
"""

from typing import Any

__all__ = ["cpu_offload_config", "multi_connector", "offloads"]


def multi_connector(transfer: dict[str, Any] | None, connector: dict[str, Any]) -> dict[str, Any]:
    """``--kv-transfer-config`` with *connector* alone, or after the P to D *transfer* connector in a MultiConnector."""
    if transfer is None:
        return connector
    return {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"connectors": [transfer, connector]},
    }


def cpu_offload_config(transfer: dict[str, Any] | None, cpu_bytes: int) -> dict[str, Any]:
    """
    ``--kv-transfer-config`` for a worker that offloads its KV cache to *cpu_bytes* of pinned host
    memory, the total across its GPUs, beside the P to D *transfer* connector if any. vLLM's own
    ``--kv-offloading-size`` replaces the transfer connector, so it cannot be used with one.
    """
    offload = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": cpu_bytes},
    }
    return multi_connector(transfer, offload)


def offloads(role: str) -> bool:
    """
    Whether a worker of *role* uses a KV cache tier beyond its GPU, a store or CPU offload: prefill,
    or the server when aggregated; not decode.
    """
    return role != "decode"
