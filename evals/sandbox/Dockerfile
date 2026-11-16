# ==============================================================================
# Zigma ADLC Phase 4: Ephemeral Evaluation Sandbox Container
# Provides isolated, non-root execution with restricted network egress
# ==============================================================================

FROM rust:1.80-slim-bookworm

LABEL maintainer="Zigma Systems Engineering <security@zigma.ai>"
LABEL description="Ephemeral evaluation sandbox for ADLC Phase 4 Behavioral Validation"

# Install minimal evaluation dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    curl \
    git \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged non-root evaluation runner
RUN groupadd -g 10001 evaluser && \
    useradd -u 10000 -g evaluser -m -s /bin/bash evaluser

WORKDIR /workspace

# Restrict network and file permissions
USER evaluser

ENV RUST_BACKTRACE=1 \
    CARGO_NET_OFFLINE=true \
    ZIGMA_SANDBOX_ACTIVE=true

CMD ["cargo", "test", "-p", "zigma-core", "--test", "behavioral_validation_test"]
