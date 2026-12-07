FROM ghcr.io/ggml-org/llama.cpp:server-cuda

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/rentlens
COPY src/rentml/__init__.py src/rentml/description_fields.py src/rentml/description_api.py src/rentml/description_numeric.py rentml/
ENV PYTHONDONTWRITEBYTECODE=1 \
    LD_LIBRARY_PATH=/app:${LD_LIBRARY_PATH} \
    RENTLENS_GGUF=/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
USER 65532:65532
EXPOSE 8000
HEALTHCHECK NONE
ENTRYPOINT ["python3", "-m", "rentml.description_api"]
