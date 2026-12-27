FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG LEVEL_ZERO_VERSION=1.34.0
ARG LEVEL_ZERO_UBUNTU_VERSION=u24.04

LABEL org.opencontainers.image.source="https://github.com/yuuichieguchi/Phollama"
LABEL org.opencontainers.image.description="Prebuilt Intel oneAPI, GPU oneDNN, and Level Zero SDK builder image for Phollama SYCL"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        libcurl4-openssl-dev \
        liburing-dev \
        libssl-dev \
        file \
        python3 \
        wget \
        ca-certificates \
        ccache \
    && cd /tmp \
    && wget -q "https://github.com/oneapi-src/level-zero/releases/download/v${LEVEL_ZERO_VERSION}/libze1_${LEVEL_ZERO_VERSION}%2B${LEVEL_ZERO_UBUNTU_VERSION}_amd64.deb" -O libze1.deb \
    && wget -q "https://github.com/oneapi-src/level-zero/releases/download/v${LEVEL_ZERO_VERSION}/libze-dev_${LEVEL_ZERO_VERSION}%2B${LEVEL_ZERO_UBUNTU_VERSION}_amd64.deb" -O libze-dev.deb \
    && apt-get install -y --no-install-recommends ./libze1.deb ./libze-dev.deb \
    && rm -f libze1.deb libze-dev.deb \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu \
    && cd /tmp \
    && wget -q "https://registrationcenter-download.intel.com/akdlm/IRC_NAS/aef232d2-aac5-4cd6-bceb-911019bbb6a8/intel-deep-learning-essentials-2026.2.0.640_offline.sh" -O intel-deep-learning-essentials_offline.sh \
    && bash intel-deep-learning-essentials_offline.sh -s -a --silent --eula accept \
    && rm -f intel-deep-learning-essentials_offline.sh \
    && wget -q "https://registrationcenter-download.intel.com/akdlm/IRC_NAS/46452a4a-7b7f-49f2-be4c-602a900180bb/intel-onednn-2026.1.0.625_offline.sh" -O intel-onednn_offline.sh \
    && bash intel-onednn_offline.sh -s -a --silent --eula accept \
    && rm -f intel-onednn_offline.sh \
    && test -f /opt/intel/oneapi/setvars.sh

ENV ONEAPI_ROOT=/opt/intel/oneapi/
