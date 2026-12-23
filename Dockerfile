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

# vehicle-mcp (POST /chat spawns it over stdio, D-121) lives in its own uv tool venv so its
# dependencies never clash with the server's; the entry point is linked into /usr/local/bin.
# Pinned to a release tag (bump deliberately; tag v0.2.0 = commit 4ae4f3b).
ARG VEHICLE_MCP_TAG=v0.2.0
RUN UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin UV_PYTHON_DOWNLOADS=never \
    uv tool install "vehicle-mcp @ git+https://github.com/vehicle-platform/vehicle-mcp@${VEHICLE_MCP_TAG}" \
    && test -x /usr/local/bin/vehicle-mcp

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --extra mqtt --extra chat

COPY . .
RUN uv sync --frozen --no-dev --extra mqtt --extra chat

# Run as an unprivileged user (audit A-12). An existing root-owned data volume needs a one-off
# `chown -R 10001:10001` (see README Deployment).
# The group id is fixed too: host files mounted for the server are readable by group 10001.
RUN groupadd --gid 10001 vehicle \
    && useradd --system --uid 10001 --gid 10001 --no-create-home vehicle \
    && mkdir -p /data && chown vehicle:vehicle /data
ENV VEHICLE_DATA_DIR=/data
VOLUME ["/data"]
USER vehicle

EXPOSE 8000

CMD ["vehicle-server", "serve", "--host", "0.0.0.0", "--port", "8000"]
