# Portfolio hub: one container, listening on $PORT. Deployed on Google Cloud Run (see docs/DEPLOY.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 WARM_START=1 \
    PYTHONPATH=/app/packages/retail_sim:/app/packages/retail_core:/app/web:/app/products/retail-analyst-agent:/app/products/also-bought-recs:/app/products/next-purchase-recs:/app/products/category-search-ranking:/app/products/demand-forecasting:/app/products/fulfillment-forecasting:/app/products/retail-analytics-sql

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# Run without root. The user owns /app because the build writes data/ and artifacts/ there.
RUN useradd -m -u 1000 user && mkdir /app && chown user /app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user packages packages
COPY --chown=user products products
COPY --chown=user web web
COPY --chown=user tools tools
COPY --chown=user Makefile pyproject.toml ./

USER user
# Data and pipeline artifacts are deterministic, so they are built into the image instead of committed.
RUN python -m retail_sim --out data && python tools/run_pipelines.py

EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
