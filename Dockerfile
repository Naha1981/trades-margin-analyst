# Hugging Face Spaces / Render / any Docker host. Panel listens on $PORT.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# The sample window is pinned to one end date on purpose: a demo whose totals
# move with every deploy cannot be quoted to a client.
RUN python scripts/generate_trades_data.py --end-date 2026-12-31 && python db/init_duckdb.py

EXPOSE 7860
# Render injects $PORT; elsewhere it falls back to 7860.
CMD ["sh", "-c", "panel serve app.py --port ${PORT:-7860} --address 0.0.0.0 --allow-websocket-origin '*' --num-procs 1"]
