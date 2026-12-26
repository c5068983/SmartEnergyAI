FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

# Install CPU-only PyTorch
RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    --no-deps torch==2.15.0

RUN python -m pip install -r requirements.txt && \
    python -m pip check

# Create non-root application user
RUN useradd --create-home --uid 10001 appuser

# Copy application source
COPY --chown=appuser:appuser . .

# Create persistent storage directories
RUN mkdir -p /app/runtime /app/staticfiles && \
    chown -R appuser:appuser /app/runtime /app/staticfiles

USER appuser

EXPOSE 8000

CMD ["gunicorn", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", \
     "--timeout", "180", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "backend.wsgi:application"]