FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src /app/src
COPY scripts /app/scripts
COPY configs /app/configs

ENV PYTHONPATH=/app/src

ENTRYPOINT ["python", "-m", "qdrant_bge_stack.cli"]
