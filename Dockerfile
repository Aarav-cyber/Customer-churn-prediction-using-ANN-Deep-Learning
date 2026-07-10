FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal; tensorflow wheel brings its own libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
# Trained artifacts are baked into the image at build time.
# Run `python -m src.download_data && python -m src.train` locally first,
# or mount /app/models as a volume instead if you train out-of-band.
COPY models/ ./models/

ENV MODEL_DIR=models
ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
