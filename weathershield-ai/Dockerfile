# WeatherShield AI Service (FastAPI + OpenCV + YOLOv8 via ONNX Runtime), CPU-only.
# Sized for Render Free (512MB RAM, ~0.1 CPU): no PyTorch at runtime.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Non-root user with uid 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code and the exported model (models/best.onnx is required)
COPY --chown=user . .
RUN test -f models/best.onnx || (echo "ERROR: models/best.onnx is missing" && exit 1)

USER user

ENV PORT=7860 \
    MODEL_PATH=models/best.onnx \
    ORT_THREADS=1 \
    OMP_NUM_THREADS=1
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}/health', timeout=4)"

# Shell form so Render's $PORT is honoured; exec makes uvicorn PID 1 for clean shutdown
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
