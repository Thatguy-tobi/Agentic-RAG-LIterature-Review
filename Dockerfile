# Backend image for the Agentic RAG API (FastAPI + core pipeline).
#
# The base image ships a CUDA-matched torch, which removes the single biggest
# source of deploy breakage (CPU-only wheels silently replacing the CUDA build).
# Data (ChromaDB, PDFs, processed JSON) lives on a mounted volume, not the image.
#
# Build:  docker build -t fyp-backend .
# Run  :  docker run --gpus all -p 8000:8000 \
#           -v /workspace/data:/app/data --env-file .env fyp-backend
#
# The frontend is NOT in this image; it deploys separately (Render) with
# requirements-frontend.txt.

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# Torch comes from the base image; installing the rest on top keeps the
# CUDA-matched build intact (pip will see torch>=2.4.1 already satisfied).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core ./core
COPY backend ./backend
COPY scripts ./scripts

EXPOSE 8000

# Single worker by design: job state is in-process and one GPU serves one model.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
