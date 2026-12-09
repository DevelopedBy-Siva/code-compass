"""Download model snapshots into the image during a production build."""

import os

from huggingface_hub import snapshot_download


for model_var, default_id, rev_var in (
    ("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B", "EMBEDDING_MODEL_REVISION"),
    ("RERANKER_MODEL_ID", "Qwen/Qwen3-Reranker-0.6B", "RERANKER_MODEL_REVISION"),
):
    model_id = os.getenv(model_var, default_id).strip()
    revision = os.getenv(rev_var, "").strip() or None
    print(f"[build] Preloading {model_id} (revision={revision or 'default'})", flush=True)
    snapshot_path = snapshot_download(repo_id=model_id, revision=revision)
    print(f"[build] Cached {model_id} at {snapshot_path}", flush=True)
