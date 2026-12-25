# Build with CPU (default) or GPU:
#   docker build --build-arg DEVICE=cpu -t indian-anpr:cpu .
#   docker build --build-arg DEVICE=gpu -t indian-anpr:gpu .
ARG DEVICE=cpu
ARG BASE_CPU=python:3.11-slim
ARG BASE_GPU=nvidia/cuda:12.4.1-runtime-ubuntu22.04

FROM ${BASE_CPU} AS base-cpu
FROM ${BASE_GPU} AS base-gpu
FROM base-${DEVICE} AS final

ARG DEVICE
ENV PYTHONUNBUFFERED=1 \
    ANPR_DEVICE=${DEVICE}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip libgl1 libglib2.0-0 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt config.yaml ./
RUN python3 -m pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY eval/ ./eval/
COPY tools/ ./tools/
COPY app.py server.py ./

EXPOSE 8000
CMD ["python3", "server.py"]
