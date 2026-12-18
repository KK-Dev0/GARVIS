# GARVIS — Hardened Non-Root Read-Only Container (Blueprint v4.0 [AUDIT-2.4], D4)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRIAGE_ENV=production \
    TRIAGE_HOST=0.0.0.0 \
    TRIAGE_PORT=8000 \
    TRIAGE_DRY_RUN=true \
    TRIAGE_DB_PATH=/var/lib/triage/triage.db

RUN groupadd --gid 10001 garvis \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home garvis \
    && mkdir -p /app /var/lib/triage \
    && chown -R garvis:garvis /app /var/lib/triage

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY data/label_map.yaml data/priority_map.yaml ./data/
COPY data/sample ./data/sample
COPY static ./static
COPY templates ./templates
COPY results ./results

RUN pip install --no-cache-dir ".[ml]" \
    && chown -R garvis:garvis /app

USER 10001:10001

VOLUME ["/var/lib/triage"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "triage.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
