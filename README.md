# Code Compass

**Explore unfamiliar GitHub repositories with answers grounded in their source code.**

Code Compass indexes public repositories, retrieves and reranks relevant code, and answers questions with file and line citations.

![Code Compass repository selection](images/landing.webp)

### Product screenshots

![Code Compass repository chat](images/chat1.webp)

<table>
  <tr>
    <td><img src="images/chat2.webp" alt="Code Compass grounded answer"></td>
    <td><img src="images/chat3.webp" alt="Code Compass answer with source details"></td>
  </tr>
</table>

## Pinned retrieval evaluation

The controlled 120-query evaluation uses 40 questions each for Documenso, FastAPI, and Django, with immutable repository commits and a pinned dataset hash. The current production default remains `full_logits` at batch size 4 pending target-GPU (`ml.g5.xlarge` A10G) validation. On an A100, combining the NumPy inverted BM25 index, precomputed path/intent scoring, parallel Qdrant + lexical execution, and length-sorted `last_token_logits` batching (batch size 8, 16,384-token budget) reduced retrieval P50 from 2.10 s to 0.68 s (-67.6%), P95 from 3.97 s to 1.28 s (-67.7%), and peak reserved GPU memory from 38.06 GB to 7.94 GB (-79.1%), while preserving Hit@1/5/8.

| Configuration | Hit@1 | Hit@5 | Hit@8 | MRR@8 | Retrieval P50 / P95 |
|---|---:|---:|---:|---:|---:|
| Baseline (`full_logits`, batch 4) | 60.8% | 82.5% | 89.2% | 0.7024 | 2.10 / 3.97 s |
| Optimized (`last_token_logits`, batch 8, length-sorted) | 60.8% | 82.5% | 89.2% | 0.7022 | 0.68 / 1.28 s |

Hit@K measures whether a relevant file appears in the first K results. MRR@8 is the mean reciprocal rank of the first relevant result within the first eight. These are retrieval results on an A100 against the pinned read-only corpus, not answer-quality or A10G production capacity scores. See the [evaluation methodology](docs/evaluation.md) and [performance findings and limitations](docs/performance.md).

## How it works

```text
Public GitHub repository
    │
    ▼
Clone + code-aware parse
    │
    ├──► Symbol-aware chunks ──► Qwen3 embeddings ──► Qdrant Cloud
    └──► BM25 lexical index

Developer question
    │
    ▼
React app + Vercel Hobby proxy (DEMO_ACCESS_PASSCODE + X-Proxy-Secret)
    │  HTTPS (*.cloudfront.net)
    ▼
Amazon CloudFront (VPC Origin) ──► Internal ALB (:80)
                                      │
                                      ▼
                                  ECS Fargate task (2 vCPU / 8 GB)
                                      ├── FastAPI CPU (--workers 1, port 8000)
                                      │     ├── Redis sidecar (127.0.0.1:6379, 256 MB LRU)
                                      │     ├── Qdrant Cloud (semantic + lexical search)
                                      │     ├── BM25 + path and intent signals
                                      │     ├── SageMaker ml.g5.xlarge GPU endpoint
                                      │     │      └── Qwen3 embeddings + reranking
                                      │     └── Amazon Bedrock generation
                                      │            └── answer with source citations
```

The indexer uses Tree-sitter to split code around symbols, with bounded fallback chunks for other files. Retrieval combines dense search, BM25, path and intent signals, then Reciprocal Rank Fusion and model reranking. The generation step receives selected evidence and returns citations linked to retrieved sources. Qdrant keeps repository indexes available across sessions.

The application uses a split CPU/GPU runtime: set `INFERENCE_MODE=sagemaker` (production AWS) or `INFERENCE_MODE=http` with `INFERENCE_SERVICE_URL` (local split processes) on the CPU app (`SERVICE=cpu`) to call the dedicated embedding/reranking service (`SERVICE=inference`). `SERVICE=legacy` retains the previous monolithic SageMaker image for rollback. The Vercel API proxy (`ui/api/proxy.js`) enforces a private demo passcode (`DEMO_ACCESS_PASSCODE`) and forwards requests over HTTPS to the CloudFront VPC-origin entrypoint (`BackendApiUrl`) using a server-side shared secret (`PROXY_SHARED_SECRET`).

The split runtime, container configurations, ECS Redis sidecar CloudFormation template (`infra/code-compass-infra.yaml`), Vercel Hobby demo gate, teardown script (`scripts/teardown.sh`), and consolidated CI/CD pipeline (`.github/workflows/ci-cd.yml`) are implemented and tested locally, while live AWS provisioning, `ml.g5.xlarge` (A10G) GPU validation, live Bedrock testing, and end-to-end browser acceptance tests remain for the temporary deployment phase. See the [architecture](docs/architecture.md) and [deployment guide](docs/deployment.md).

### Deployment evidence

| GitHub Actions CI/CD | SageMaker endpoint |
|---|---|
| ![Successful GitHub Actions deployment](images/cicd.png) | ![SageMaker endpoint in service](images/sagemaker.png) |

| CloudWatch logs | Vercel deployment |
|---|---|
| ![CloudWatch deployment logs](images/cloudwatch.png) | ![Successful Vercel deployment](images/vercel.png) |

## Local development

Prerequisites: Python 3.11+, Node.js 18+, Docker (for optional local Redis caching), a reachable Qdrant instance, and AWS credentials with access to the configured Bedrock model. Embedding and reranking models are downloaded on first use; CUDA or Apple Silicon MPS is recommended.

1. Start a localhost-only Redis container (optional; retrieval falls back cleanly when Redis is unavailable):

   ```bash
   docker run -d --name code-compass-redis -p 127.0.0.1:6379:6379 redis:latest
   ```

2. Configure backend settings in `server/.env` (start from [`server/.env.example`](server/.env.example)). At minimum set `QDRANT_URL`, `QDRANT_API_KEY` when required, `AWS_REGION`, and `REDIS_URL=redis://127.0.0.1:6379/0`.
3. Start the backend (or run split CPU + local MPS/GPU processes as described in [deployment and operations](docs/deployment.md)):

   ```bash
   conda activate cc  # or python3 -m venv .venv && source .venv/bin/activate
   pip install -r server/requirements.txt
   cd server
   PORT=8000 python server_app.py
   ```

4. In another terminal, start the UI:

   ```bash
   cd ui
   npm ci
   cp .env.example .env
   npm start
   ```

Open `http://localhost:3000`. Local UI configuration points to the backend at `http://localhost:8000`. See [deployment and operations](docs/deployment.md) for environment variables, API examples, and production setup.

## Limitations

- Only public GitHub repositories are supported.
- Session metadata, in-memory chunk stores, and BM25/path indexes are process-local (`--workers 1`); background indexing runs in a bounded in-process worker pool (`MAX_CONCURRENT_INDEX_JOBS`) so active jobs do not survive a process restart, though stale Redis job state is recovered on restart and committed Qdrant generations remain intact.
- Redis caching (`query_embedding`, `retrieval`, `repo_metadata`, and temporary `job_state`) is fail-open and bounded by TTLs and value size limits; Qdrant remains the authoritative source of index validity.
- Session IDs scope requests but do not authenticate individual end users. In the temporary Vercel Hobby deployment, `DEMO_ACCESS_PASSCODE` gates browser and proxy access via a signed `HttpOnly` cookie while `X-Proxy-Secret` authenticates Vercel to ECS.
- The system does not construct a call graph or dependency graph.

## Project documentation

- [Evaluation methodology and commands](docs/evaluation.md)
- [Architecture and design decisions](docs/architecture.md)
- [Measured performance and trade-offs](docs/performance.md)
- [Deployment and operations guide](docs/deployment.md)
- [Backend configuration example](server/.env.example)
- [Frontend configuration example](ui/.env.example)
