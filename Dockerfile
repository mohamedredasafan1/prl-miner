# PEARL-OPS miner image: detect the card -> benchmark every candidate miner on the real pool -> mine with the winner.
# UNTESTED on a GPU (built and run only in Phase 4 benchmarks). Pinned commits/versions; bump deliberately.
# Build with 12.9 (tominer also compiles for sm_103a, unknown to 12.8); run on 12.8, whose base image accepts hosts with
# older drivers
ARG BUILD_CUDA=12.9.1
ARG CUDA=12.8.1
FROM nvidia/cuda:${BUILD_CUDA}-devel-ubuntu24.04 AS build
# No clang here: tominer prefers clang++ over nvcc when it finds one, and Ubuntu's clang 18 has no sm_120 (RTX 50)
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential pkg-config \
        libssl-dev && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.95.0
ENV PATH=/root/.cargo/bin:$PATH
# blackwell_pearl_miner (ISC, 0% fee, sm_120 only; --test-fp8 measures the V4 speed ratio)
ARG BPM_SHA=7c0adf16523bc1a40604704586567d9d8e309a65
RUN git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git /src/bpm && cd /src/bpm && \
    git checkout $BPM_SHA && git submodule update --init --recursive && cargo build --release && \
    install -D target/release/bpm /out/bpm
# tominer (MIT, 0% fee, sm_75..sm_120a)
ARG TOMINER_SHA=b86bf2aa11a5a1fd8c2f1cab4de402a48f9fc4ac
RUN git clone https://github.com/tomprl/tominer.git /src/tominer && cd /src/tominer && git checkout $TOMINER_SHA && \
    cargo xtask build-kernels --vendor cuda --json && \
    TOMINER_EMBED_CUDA_PRLKB=/src/tominer/target/prlkb/tominer-cuda.prlkb cargo xtask build-release --self-contained --json && \
    install -D target/release/tominer /out/tominer
# The kernels are embedded: a separate bundle is only found next to the binary, and without it tominer mines nothing
# krig-miner (Kryptex binary; has a dev-fee pool, size not published in its README)
ARG KRIG=1.8.2
RUN curl -sSfL https://github.com/kryptex/krig-miner/releases/download/v${KRIG}/krig-miner-${KRIG}-linux-x64.tar.gz \
      | tar -xz -C /out && mv "$(find /out -maxdepth 2 -type f -name krig-miner | head -1)" /out/krig-miner || true

FROM nvidia/cuda:${CUDA}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /opt/miners/
# A missing miner or library must fail the build, not the paid benchmark (the host's driver supplies libcuda)
RUN for m in bpm tominer krig-miner; do test -x "/opt/miners/$m" || { echo "missing miner: $m"; exit 1; }; \
    if ldd "/opt/miners/$m" | grep "not found" | grep -vE "libcuda\.so|libnvidia"; then echo "missing library for $m"; exit 1; fi; done
COPY autominer.py /opt/autominer.py
ENV POOL_URL="" WALLET="" WORKER=po BENCH_MIN=10 ALLOW_POWER_RAISE=1 MINERS=""
ENTRYPOINT ["python3", "-u", "/opt/autominer.py"]
