FROM nvidia/cuda:11.8-base-ubuntu20.04

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.9 \
    python3-pip \
    python3.9-dev \
    build-essential \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip3 install --upgrade pip
RUN pip3 install -r requirements.txt

# Copy project files
COPY src/ ./src/
COPY notebooks/ ./notebooks/
COPY config/ ./config/
COPY scripts/ ./scripts/

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/models /app/results /app/logs

# Expose ports
EXPOSE 8888 5000 6006

CMD ["python3", "-c", "print('Climate Change Impact Predictor Environment Ready')"]
