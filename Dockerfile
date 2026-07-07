# Use an official, lightweight Python base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Set the working directory
WORKDIR /app

# Install system dependencies (build-essential needed for some python packages if compiled)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Optimize PyTorch installation for CPU-only to drastically reduce image size (saves ~1.5 GB)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application files
COPY config.py .
COPY openapi.yaml .
COPY data/ ./data/
COPY src/ ./src/
COPY eval/ ./eval/
COPY outputs/ ./outputs/

# Pre-download the sentence-transformers model during build phase to avoid runtime latency
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Set the default command to run a single ad-hoc ticket generation.
# Users can override this to run evaluations or batch scripts.
ENTRYPOINT ["python"]
CMD ["src/run_pipeline.py", "Cancel my subscription", "I want to terminate my membership today."]
