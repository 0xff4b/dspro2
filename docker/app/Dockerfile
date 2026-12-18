# RentLens Dash app for Azure Container Apps (build context: repository root).
#   docker build -f docker/app/Dockerfile -t rentlens-app .
#   docker run --rm -p 127.0.0.1:8050:8050 rentlens-app
# Build args: BUNDLE (file in models/, default: the probe bundle with listing details and photos),
# PHOTOS=0 skips PyTorch and the image backbones (for bundles without a photo variant).
FROM ghcr.io/astral-sh/uv:0.12.18 AS uv

FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ARG BUNDLE=rent_bundle_v2_preview.joblib
ARG PHOTOS=1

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
    NUMBA_CACHE_DIR=/tmp/numba \
    HF_HOME=/app/hf \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --extra app --extra serve

# Photo variant: CPU-only PyTorch (the locked CUDA wheels add ~3 GB) at the locked versions, and
# the CLIP and DINOv2 weights baked in, so uploads work without downloads at run time.
RUN if [ "$PHOTOS" = 1 ]; then \
        uv pip install --python /app/.venv/bin/python \
            --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0" \
        && uv pip install --python /app/.venv/bin/python "transformers==5.17.0" \
        && /app/.venv/bin/python -c "from transformers import AutoModel, CLIPModel; \
CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); \
AutoModel.from_pretrained('facebook/dinov2-small')" \
        && chmod -R a+rwX /app/hf; \
    fi

COPY src ./src
# --inexact keeps the photo packages installed above.
RUN uv sync --frozen --no-dev --inexact --extra app --extra serve

# Served model and app data (paths as in rentml.config, ROOT=/app).
COPY models/${BUNDLE} models/
COPY data/app/qoli_municipalities.parquet data/app/qoli_hectares.parquet data/app/
COPY data/app/comparis data/app/comparis
ENV RENTML_MODEL_BUNDLE=/app/models/${BUNDLE} \
    HF_HUB_OFFLINE=1

USER 65532:65532
EXPOSE 8050
CMD ["/app/.venv/bin/gunicorn", "--bind", "0.0.0.0:8050", "--workers", "1", "--threads", "8", \
     "--timeout", "300", "--access-logfile", "-", "rentml.wsgi:create_server()"]
