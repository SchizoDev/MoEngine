# syntax=docker/dockerfile:1
#
# Container image for MoEngine (MixtureOfEngines): pure C++20/CUDA Blackwell inference engine,
# native C++ HTTP/SSE OpenAI server, and WebUI on an NVIDIA CUDA 13 runtime (zero Python runtime).
#
# Build from the repository root:
#   docker build -t moengine .
#
# Mounts:
#   /data    moengine_config.json (v2) and optional engine logs
#   /models  official .safetensors model directories

ARG CUDA_TAG=13.4.3

# ------------------------------------------------------------------ build stage
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

ARG MOENGINE_MODELS=all
ARG MOENGINE_PLUGINS=""

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake ninja-build pkg-config git \
        libcurl4-openssl-dev libwebp-dev liburing-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/moengine
COPY . /opt/moengine/

RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DMOENGINE_MODELS="${MOENGINE_MODELS}" \
        -DMOENGINE_PLUGINS="${MOENGINE_PLUGINS}" \
    && cmake --build build -j"$(nproc)" --target moengine moengine-vision

# ----------------------------------------------------------------- final stage
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libcurl4 libwebp7 liburing2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /data

COPY --from=builder /opt/moengine/bin              /opt/moengine/bin
COPY --from=builder /opt/moengine/web              /opt/moengine/web
COPY --from=builder /opt/moengine/data             /opt/moengine/data
COPY --from=builder /opt/moengine/LICENSE \
                    /opt/moengine/THIRD_PARTY_LICENSES \
                    /opt/moengine/

ENV HOME=/data \
    PATH=/opt/moengine/bin:$PATH

EXPOSE 8080

ENTRYPOINT ["moengine", "serve", "--host", "0.0.0.0"]
