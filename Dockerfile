FROM python:3.11-slim

LABEL maintainer="ADST"
LABEL description="Autonomous Data Science Team — multi-agent ML analysis"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Application code
COPY . .
RUN pip install --no-cache-dir -e . --no-deps

# Artifact directories
RUN mkdir -p \
    data \
    artifacts/plots \
    artifacts/reports \
    artifacts/models \
    artifacts/preprocessing \
    artifacts/mlflow \
    artifacts/chroma \
    logs

# Non-root user for security
RUN useradd -m -u 1000 adst && chown -R adst:adst /app
USER adst

# Streamlit config
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/ui/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
