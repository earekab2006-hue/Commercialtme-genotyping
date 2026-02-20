FROM python:3.12-slim

LABEL maintainer="Elizabeth Baker"
LABEL description="TME-Inferred Genotyping: predict driver mutations from RNA expression"

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional: API server dependencies
RUN pip install --no-cache-dir fastapi uvicorn python-multipart

# Copy package
COPY predict.py .
COPY api.py .
COPY signatures.json .
COPY models/ ./models/

# Expose API port
EXPOSE 8000

# Default: run API server
# Override with: docker run tme-genotyping python predict.py --help
CMD ["python", "api.py"]
