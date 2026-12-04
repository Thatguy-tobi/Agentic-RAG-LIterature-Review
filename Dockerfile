# Backend image for the Agentic RAG API (FastAPI + core pipeline).
#
# The base image ships a CUDA-matched torch, which removes the single biggest
# source of deploy breakage (CPU-only wheels silently replacing the CUDA build).
# Data (ChromaDB, PDFs, processed JSON) lives on a mounted volume, not the image.
# The website (src/website/) is left out by .dockerignore.
#
# Build:  docker build -t fyp-backend .
# Run  :  docker run --gpus all -p 8000:8000 \
#           -v /workspace/local_data:/app/local_data --env-file .env fyp-backend
#
# The frontend is NOT in this image; it deploys separately (Render) with
# requirements-frontend.txt.

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# Torch comes from the base image; installing the rest on top keeps the
# CUDA-matched build intact (pip will see torch>=2.4.1 already satisfied).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY build_knowledge ./build_knowledge
COPY fine_tuning ./fine_tuning
COPY experiments ./experiments

EXPOSE 8000

# Single worker by design: job state is in-process and one GPU serves one model.
CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
