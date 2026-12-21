# Ground Insight OCI image for Podman.
# This is the same image definition as the Dockerfile.
# Kubernetes can orchestrate this same image later.

FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GROUND_INSIGHT_HOST=0.0.0.0

RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ground-insight

COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel \
    && pip install -r requirements.txt

COPY Gwldd.ipynb .
COPY src ./src
COPY containers/entrypoint.py ./containers/entrypoint.py

RUN useradd --create-home --uid 1000 insight \
    && chown -R insight:insight /opt/ground-insight

USER insight

EXPOSE 8888 8050-8070

ENTRYPOINT ["python", "containers/entrypoint.py"]
