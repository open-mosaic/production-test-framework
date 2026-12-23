# A Mooncake master and store client for a store server without GPUs: BASE, a Python image, with
# the Mooncake build that needs no CUDA at MOONCAKE_VERSION, the version in the vLLM workers' image,
# and the libraries it loads, RDMA's among them.
ARG BASE=python:3.12-slim
FROM ${BASE}
ARG MOONCAKE_VERSION
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         libibverbs1 ibverbs-providers librdmacm1 libnuma1 libcurl4 libgssapi-krb5-2 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "mooncake-transfer-engine-non-cuda==${MOONCAKE_VERSION}"
