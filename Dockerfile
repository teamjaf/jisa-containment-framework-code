FROM python:3.12-slim

LABEL description="Containment-Centric Security for Agentic LLMs — prototype and experiments"

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (pinned)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    pyyaml==6.0.2 \
    numpy==1.26.4 \
    scipy==1.13.1 \
    scikit-learn==1.5.2 \
    pytest==8.3.2 \
    pytest-cov==5.0.0

# Copy project
COPY . .

# Run full pipeline: experiments → statistics → compliance → theorems → tests
CMD ["sh", "-c", \
    "python evaluation/experiment_runner.py && \
     python evaluation/statistics.py && \
     python evaluation/compliance_matrix.py && \
     python evaluation/interrater.py && \
     python formal_model/verify_theorems.py && \
     pytest tests/ -v --tb=short"]
