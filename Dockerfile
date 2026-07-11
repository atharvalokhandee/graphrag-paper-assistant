# Containerizes the Streamlit app + Python backend.
# Neo4j (AuraDB) and LM Studio remain external -- AuraDB is already cloud-hosted,
# and LM Studio is a host-machine GUI app that can't run inside a container.
FROM python:3.10-slim

WORKDIR /app

# Install system deps needed by PyMuPDF (fitz) and other native wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# data/ is where downloaded PDFs and the Chroma vector store live.
# Mount this as a volume at runtime so ingested data survives container restarts.
RUN mkdir -p data/papers data/chroma_store

EXPOSE 8501

WORKDIR /app/src

# Streamlit needs these flags to run correctly inside a container (no browser
# auto-open, listen on all interfaces so the port mapping works)
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
