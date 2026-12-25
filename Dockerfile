FROM python:3.12-slim

# Node.js is required for REA (rea-agents@7.2.0) over MCP
RUN apt-get update && apt-get install -y --no-install-recommends \
    nodejs npm git \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g rea-agents@7.2.0

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY frontend ./frontend

# Allow non-root container users (e.g. Hugging Face Spaces UID 1000) to write DB, deployments, and npm/npx cache
RUN mkdir -p /app/backend/deployments \
    && chmod -R 777 /app/backend/deployments

WORKDIR /app/backend

ENV HOME="/tmp" \
    NPM_CONFIG_CACHE="/tmp/.npm" \
    APP_DB="/tmp/snapdock.db" \
    ALLOWED_HOSTS="*" \
    HOST="0.0.0.0" \
    PORT="7860" \
    DISABLE_LOCAL_DEPLOY="1"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
