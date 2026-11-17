# vehicle-server: ingestion, storage and validation of vehicle-platform ride sessions.
#
# Build context must be the vehicle-server repo root with the
# external/vehicle-defs submodule already checked out
# (`git submodule update --init --recursive`) -- the defs code is never
# vendored into this repo, so it must be present at build time.

FROM python:3.11-slim AS base

# git is needed at runtime by vehicle_server.defs.defs_version() (`git describe`
# on the submodule); harmless if that call falls back to defs_pin.txt instead.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Pinned to the uv version CI uses (audit A-12); bump both together.
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /uvx /usr/local/bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --extra mqtt

COPY . .
RUN uv sync --frozen --no-dev --extra mqtt

# Run as an unprivileged user (audit A-12). An existing root-owned data volume needs a one-off
# `chown -R 10001:10001` (see README Deployment).
RUN useradd --system --uid 10001 --no-create-home vehicle \
    && mkdir -p /data && chown vehicle:vehicle /data
ENV VEHICLE_DATA_DIR=/data
VOLUME ["/data"]
USER vehicle

EXPOSE 8000

CMD ["vehicle-server", "serve", "--host", "0.0.0.0", "--port", "8000"]
