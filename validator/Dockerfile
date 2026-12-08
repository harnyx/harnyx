FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update \
  && apt-get install -y --no-install-recommends build-essential ca-certificates \
  && update-ca-certificates --fresh \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY pyproject.toml uv-workspace.toml uv.lock ./
COPY packages/commons/pyproject.toml ./packages/commons/pyproject.toml
COPY packages/miner-sdk/pyproject.toml ./packages/miner-sdk/pyproject.toml
COPY validator/pyproject.toml ./validator/pyproject.toml

RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --package harnyx-validator --frozen --no-dev --no-install-workspace

COPY packages/commons/README.md ./packages/commons/README.md
COPY packages/commons/src ./packages/commons/src
COPY packages/miner-sdk/README.md ./packages/miner-sdk/README.md
COPY packages/miner-sdk/src ./packages/miner-sdk/src
COPY validator/README.md ./validator/README.md
COPY validator/src ./validator/src

RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --package harnyx-validator --frozen --no-dev --no-editable

FROM python:3.11-slim AS runtime

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1 \
    PATH="/workspace/.venv/bin:${PATH}"

RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates curl gnupg libjemalloc2 util-linux e2fsprogs \
  && set -- /usr/lib/*-linux-gnu/libjemalloc.so.2 \
  && test "$#" -eq 1 \
  && test -f "$1" \
  && ln -sfn "$1" /usr/local/lib/libjemalloc.so.2 \
  && install -m 0755 -d /etc/apt/keyrings \
  && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
  && chmod a+r /etc/apt/keyrings/docker.asc \
  && printf "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian %s stable\n" "$(. /etc/os-release && echo "$VERSION_CODENAME")" \
    > /etc/apt/sources.list.d/docker.list \
  && apt-get update \
  && apt-get install -y --no-install-recommends docker-ce-cli \
  && update-ca-certificates --fresh \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY --from=builder /workspace/.venv /workspace/.venv
COPY pyproject.toml uv-workspace.toml uv.lock ./
COPY packages/commons/pyproject.toml ./packages/commons/pyproject.toml
COPY packages/miner-sdk/pyproject.toml ./packages/miner-sdk/pyproject.toml
COPY validator/pyproject.toml ./validator/pyproject.toml

ARG SOURCE_REVISION=""

ENV SOURCE_REVISION="${SOURCE_REVISION}" \
    LD_PRELOAD=/usr/local/lib/libjemalloc.so.2

ENTRYPOINT ["uv", "run", "--package", "harnyx-validator", "harnyx-validator"]
CMD []
