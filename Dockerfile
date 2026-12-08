FROM python:3.12.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# torch on its own layer, CPU-only wheel (no CUDA): it is the big, slow-changing dependency.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app
COPY src/ src/
COPY models/latenet.pt models/latenet.json models/
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

# API_KEY must be supplied at run time: docker run -e API_KEY=...
CMD ["uvicorn", "pulse_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
