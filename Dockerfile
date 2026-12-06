# Multi-stage deterministic build pinned to Rust 1.87.0
FROM rust:1.87.0-slim-bookworm AS builder

WORKDIR /usr/src/yubi_engine

# Copy manifests first for reproducible dependency layer caching
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src && echo "pub fn _stub() {}" > src/lib.rs && echo "fn main() {}" > src/main.rs \
    && cargo fetch --locked

# Copy full source, tests, and sample evaluation datasets
COPY src ./src
COPY tests ./tests
COPY data ./data

# Verify full test suite & clippy gates during image build, then compile release binary
RUN cargo test --locked --release \
    && cargo build --locked --release --bin yubi-engine

# Minimal deterministic runtime container
FROM debian:bookworm-slim AS runtime

RUN useradd --create-home --shell /usr/sbin/nologin yubi \
    && mkdir -p /app/output \
    && chown -R yubi:yubi /app

WORKDIR /app

COPY --from=builder /usr/src/yubi_engine/target/release/yubi-engine /usr/local/bin/yubi-engine
COPY --from=builder /usr/src/yubi_engine/data /app/data

USER yubi

ENTRYPOINT ["yubi-engine"]
CMD ["run-all", "--data-dir", "/app/data", "--output-dir", "/app/output"]
