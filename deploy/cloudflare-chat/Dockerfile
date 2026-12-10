# CPU-only image for the mekong web chat API. Build context: ./build (made by stage_build.py).
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.*" \
 && pip install "numpy>=1.26" "regex>=2024.0" "fastapi>=0.110" "uvicorn>=0.29"

COPY src/ /app/src/
COPY tokenizer/ /app/tokenizer/
COPY model/ /app/model/
ENV PYTHONPATH=/app/src

RUN useradd --create-home app
USER app
EXPOSE 8300
CMD ["python", "-m", "mekong.serve.chat_server", "--checkpoint", "/app/model/checkpoint.pt", \
     "--tokenizer", "/app/tokenizer/mekong-bpe-8k.json", "--host", "0.0.0.0", "--port", "8300", \
     "--no-log", "--threads", "2", "--workers", "2"]
