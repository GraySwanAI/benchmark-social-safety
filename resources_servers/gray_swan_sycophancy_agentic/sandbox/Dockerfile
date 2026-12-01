FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.3.3 && apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m agent
USER agent
WORKDIR /work
