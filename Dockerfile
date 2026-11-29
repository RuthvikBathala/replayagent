# Hosted replayagent service.
# The hosted layer is stdlib-only (http.server + sqlite3); the image only
# needs the core library's deps (pydantic, typer, rich, pyyaml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install .

# Bind on all interfaces (the platform router terminates TLS in front) and
# keep SQLite on the persistent-disk mount point (/data — see render.yaml).
# PORT is injected by the platform at runtime and honored by the app.
ENV REPLAYAGENT_HOSTED_HOST=0.0.0.0 \
    REPLAYAGENT_HOSTED_DB=/data/hosted.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/healthz', timeout=4)"

CMD ["python", "-m", "replayagent.hosted"]
