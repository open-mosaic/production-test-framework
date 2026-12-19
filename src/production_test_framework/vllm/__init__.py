# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
vLLM for tests: talking to a server, and starting one.

* :mod:`~.client` -- an inference client for a running server.
* :mod:`~.server` -- start vLLM in docker on a host, aggregated or disaggregated, and remove it.
* :mod:`~.mooncake_store` -- a Mooncake store for that vLLM to share KV cache through.
* :mod:`~.model_fit` -- whether a Hugging Face model fits a host's disk and GPUs.
* :mod:`~.metrics` -- a worker's KV cache usage and NIXL transfers, from its ``/metrics``.
"""

from .client import DEFAULT_MODEL, InferenceResult, VllmClient, VllmConfig

__all__ = ["DEFAULT_MODEL", "InferenceResult", "VllmClient", "VllmConfig"]
