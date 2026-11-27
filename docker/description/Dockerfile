FROM ghcr.io/ggml-org/llama.cpp:server-cuda

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/rentlens
COPY src/rentml/__init__.py src/rentml/description_fields.py src/rentml/description_api.py rentml/
ENV PYTHONDONTWRITEBYTECODE=1 \
    RENTLENS_GGUF=/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
USER 65532:65532
EXPOSE 8000
HEALTHCHECK NONE
ENTRYPOINT ["python3", "-m", "rentml.description_api"]
