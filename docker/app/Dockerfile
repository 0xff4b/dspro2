# RentLens Dash app for Azure Container Apps (build context: repository root).
#   docker build -f docker/app/Dockerfile -t rentlens-app .
#   docker run --rm -p 127.0.0.1:8050:8050 rentlens-app
FROM ghcr.io/astral-sh/uv:0.12.18 AS uv

FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv

# LightGBM needs the OpenMP runtime, the rasterio wheel needs libexpat.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --extra app --extra serve
COPY src ./src
RUN uv sync --frozen --no-dev --extra app --extra serve

# Served model and app data (paths as in rentml.config, ROOT=/app).
COPY models/rent_bundle_v2.joblib models/
COPY data/app/qoli_municipalities.parquet data/app/qoli_hectares.parquet data/app/
COPY data/app/comparis data/app/comparis

USER 65532:65532
EXPOSE 8050
CMD ["/app/.venv/bin/gunicorn", "--bind", "0.0.0.0:8050", "--workers", "1", "--threads", "8", \
     "--timeout", "180", "--access-logfile", "-", "rentml.wsgi:create_server()"]
