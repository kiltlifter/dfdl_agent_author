FROM python:3.14-slim

ARG DAFFODIL_VERSION=4.3.1

# Install Java runtime (required by Apache Daffodil) and fetch utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Install Apache Daffodil CLI
RUN curl -fsSL "https://archive.apache.org/dist/daffodil/${DAFFODIL_VERSION}/bin/apache-daffodil-${DAFFODIL_VERSION}-bin.tgz" \
    | tar -xz -C /opt \
    && ln -s "/opt/apache-daffodil-${DAFFODIL_VERSION}-bin" /opt/daffodil

# Install uv from the official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Configure uv and runtime paths
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src \
    PATH="/app/.venv/bin:/opt/daffodil/bin:${PATH}" \
    DAFFODIL_BIN=/opt/daffodil/bin/daffodil \
    DAFFODIL_JAVA_OPTS="-Xmx2g"

# 1. Install locked third-party dependencies first for Docker layer caching
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project

# 2. Copy application source and install the project into .venv
COPY README.md ./
COPY src ./src
RUN uv sync --locked

# Optional: uncomment to bake a pre-built RAG index into the image
# COPY data/index ./data/index

ENTRYPOINT ["python", "-m", "agent.cli"]
