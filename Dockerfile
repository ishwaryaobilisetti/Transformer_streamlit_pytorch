FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements-docker.txt .
# Install PyTorch separately with a longer timeout to avoid read timeouts on large wheel
RUN pip --default-timeout=100 install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.4.1+cpu" && \
    pip install --no-cache-dir -r requirements-docker.txt && \
    find /usr/local/lib/python*/dist-packages -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "python bootstrap.py && streamlit run app.py --server.address 0.0.0.0 --server.port 8501"]