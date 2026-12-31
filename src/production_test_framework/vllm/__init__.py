# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
vLLM for tests: talking to a server, starting one, and sizing a deployment for a load.

* :mod:`~.client` -- an inference client for a running server.
* :mod:`~.server` -- start vLLM in docker on a host, aggregated or disaggregated, and remove it.
* :mod:`~.mooncake_store` -- a Mooncake store for that vLLM to share KV cache through.
* :mod:`~.model_fit` -- whether a Hugging Face model fits a host's disk and GPUs.
* :mod:`~.metrics` -- a worker's KV cache usage and NIXL transfers, from its ``/metrics``.
* :mod:`~.speed_probe` -- a cluster's prefill, decode and KV cache push speeds, measured.
* :mod:`~.config_advisor` -- the prefill and decode layouts that keep up with a trace, ranked.
"""

from .client import DEFAULT_MODEL, InferenceResult, VllmClient, VllmConfig

__all__ = ["DEFAULT_MODEL", "InferenceResult", "VllmClient", "VllmConfig"]
