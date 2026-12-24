FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

RUN groupadd --gid 10001 assistant && useradd --uid 10001 --gid assistant -m assistant \
    && install -d -o assistant -g assistant /app/data
COPY app app
COPY scripts scripts
COPY benchmarks/arxiv_versions.json benchmarks/arxiv_versions.json
COPY alembic.ini .
COPY migrations migrations

USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
