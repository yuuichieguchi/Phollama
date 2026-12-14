FROM debian:bookworm-slim AS builder

ARG PHOLLAMA_ENABLE_LLAMACPP=ON
ARG PHOLLAMA_ENABLE_CURL=ON
ARG PHOLLAMA_ENABLE_CUDA=OFF
ARG PHOLLAMA_ENABLE_VULKAN=OFF

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    ca-certificates \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DPHOLLAMA_ENABLE_LLAMACPP=${PHOLLAMA_ENABLE_LLAMACPP} \
    -DPHOLLAMA_ENABLE_CURL=${PHOLLAMA_ENABLE_CURL} \
    -DPHOLLAMA_ENABLE_CUDA=${PHOLLAMA_ENABLE_CUDA} \
    -DPHOLLAMA_ENABLE_VULKAN=${PHOLLAMA_ENABLE_VULKAN} \
    && cmake --build build --parallel

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libcurl4 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 phollama

COPY --from=builder /src/build/Phollama /usr/local/bin/Phollama

RUN mkdir -p /models /cache && chown -R phollama:phollama /models /cache
USER phollama

ENV HOME=/home/phollama \
    XDG_CACHE_HOME=/cache

EXPOSE 11435

ENTRYPOINT ["Phollama"]
CMD ["serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "11435"]
