# Fake News Detection - Dockerfile
# Build image: docker build -t fake-news-detection .
# Run FastAPI: docker run -p 8000:8000 fake-news-detection python fastapiapp.py
# Run Streamlit: docker run -p 8501:8501 fake-news-detection python -m streamlit run streamlit_app.py --server.port 8501

# Use official Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install -r requirements.txt

# Copy application code
COPY app.py .
COPY fastapiapp.py .
COPY streamlit_app.py .

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Default command to run the FastAPI application
CMD ["python", "fastapiapp.py"]
