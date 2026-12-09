# syntax=docker/dockerfile:1.7
# The GPU runtime already contains the matching CUDA, cuDNN, and PyTorch
# libraries. A multi-stage Python build would duplicate several GB of GPU
# wheels without making the final image smaller.
FROM pytorch/pytorch:2.5.1-cuda11.8-cudnn9-runtime

ARG PRELOAD_MODELS=1
ARG EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B
ARG RERANKER_MODEL_ID=Qwen/Qwen3-Reranker-0.6B
ARG EMBEDDING_MODEL_REVISION=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
ARG RERANKER_MODEL_REVISION=e61197ed45024b0ed8a2d74b80b4d909f1255473
ARG APP_MODULE=server_app:app
ARG REQUIREMENTS_FILE=requirements.txt

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HF_HOME=/opt/ml/model-cache \
    REPO_CACHE_DIR=/opt/ml/codecompass/repos \
    APP_MODULE=${APP_MODULE} \
    EMBEDDING_MODEL_ID=${EMBEDDING_MODEL_ID} \
    RERANKER_MODEL_ID=${RERANKER_MODEL_ID} \
    EMBEDDING_MODEL_REVISION=${EMBEDDING_MODEL_REVISION} \
    RERANKER_MODEL_REVISION=${RERANKER_MODEL_REVISION}

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY ${REQUIREMENTS_FILE} /app/requirements-build.txt
# PyTorch is supplied by the CUDA base image. Keeping it pinned in the normal
# requirements file still gives local and CI environments a reproducible version.
RUN grep -v '^torch==' /app/requirements-build.txt > /tmp/container-requirements.txt \
    && pip install -r /tmp/container-requirements.txt \
    && rm /tmp/container-requirements.txt /app/requirements-build.txt

COPY --chown=app:app . /app
RUN chmod +x /app/entrypoint.sh \
    && if [ "$APP_MODULE" = "inference_app:app" ]; then \
         rm -f /app/server_app.py /app/requirements.txt /app/requirements-cpu.txt /app/requirements-inference.txt \
           /app/src/rag_system.py /app/src/repo_fetcher.py /app/src/code_parser.py \
           /app/src/vector_store.py /app/src/redis_cache.py /app/src/inference_client.py \
           /app/src/generation_context.py /app/src/config.py; \
       fi \
    && mkdir -p /opt/ml/input /opt/ml/model /opt/ml/model-cache /opt/ml/output /opt/ml/codecompass/repos \
    && chown -R app:app /opt/ml/input /opt/ml/model /opt/ml/model-cache /opt/ml/output /opt/ml/codecompass

USER app

RUN if [ "$APP_MODULE" = "server_app:app" ]; then \
      python -c 'import os, shutil; from pathlib import Path; from src.repo_fetcher import RepoFetcher; f = RepoFetcher(base_dir=os.environ["REPO_CACHE_DIR"]); p = f.base_dir / ".write-probe"; p.mkdir(exist_ok=True); (p / "ok").write_text("ok", encoding="utf-8"); shutil.rmtree(p)'; \
    fi

RUN if [ "$PRELOAD_MODELS" = "1" ]; then python /app/preload_models.py; fi

# Production builds disable model-hub network checks only after the snapshots
# have been downloaded. Development builds with PRELOAD_MODELS=0 stay online.
ENV HF_HUB_OFFLINE=${PRELOAD_MODELS} \
    TRANSFORMERS_OFFLINE=${PRELOAD_MODELS}

EXPOSE 8080
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/ping', timeout=4)" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
