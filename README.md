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

The controlled 120-query evaluation uses 40 questions each for Documenso, FastAPI, and Django, with immutable repository commits and a pinned dataset hash. The current baseline is the production-default `full_logits` reranker at batch size 4. The `last_token_logits` batch-4 candidate matched its retrieval metrics and selected evidence, but remains unpromoted pending target-GPU validation and numerical-parity review.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Hit@1 | 60.8% | 60.8% |
| Hit@5 | 82.5% | 82.5% |
| Hit@8 | 89.2% | 89.2% |
| MRR@8 | 0.7024 | 0.7024 |

Hit@K measures whether a relevant file appears in the first K results. MRR@8 is the mean reciprocal rank of the first relevant result within the first eight. These are retrieval results, not answer-quality or production load scores. Reusing path features reduced production-default retrieval P50 from 12.11 s to 2.08 s and P95 from 28.15 s to 4.65 s, with identical query rankings, selected evidence, and candidate scores across the pinned corpus. The optimized run used an A100; production GPU validation remains outstanding. See the [evaluation methodology](docs/evaluation.md) and [performance findings and limitations](docs/performance.md).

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
React app on Vercel
    │  Vercel OIDC + SigV4
    ▼
API Gateway (AWS_IAM) ──► ECS Fargate / CPU FastAPI
                              │
                              ├──► Qdrant semantic + lexical search
                              ├──► BM25 + path and intent signals
                              ├──► SageMaker GPU inference endpoint
                              │      └── embeddings + reranking
                              └──► Amazon Bedrock generation
                                     └── answer with source citations
```

The indexer uses Tree-sitter to split code around symbols, with bounded fallback chunks for other files. Retrieval combines dense search, BM25, path and intent signals, then Reciprocal Rank Fusion and model reranking. The generation step receives selected evidence and returns citations linked to retrieved sources. Qdrant keeps repository indexes available across sessions.

The application supports a split runtime: set `INFERENCE_MODE=sagemaker` on the CPU app to call a dedicated embedding/reranking endpoint. `SERVICE=cpu` and `SERVICE=inference` build separate images; the default `SERVICE=legacy` retains the previous monolithic image for rollback. The Vercel adapter supports SigV4-authenticated API Gateway requests through `CODE_COMPASS_API_URL`, while leaving the existing direct SageMaker route available until migration.

The split runtime and proxy path are implemented and tested locally, but the ECS/API Gateway resources have not been provisioned and no production migration or target-GPU validation has run. The existing SageMaker monolith remains the production rollback path. GitHub Actions production deployment is still explicit and manual. See the [architecture](docs/architecture.md) and [deployment guide](docs/deployment.md).

### Deployment evidence

| GitHub Actions CI/CD | SageMaker endpoint |
|---|---|
| ![Successful GitHub Actions deployment](images/cicd.png) | ![SageMaker endpoint in service](images/sagemaker.png) |

| CloudWatch logs | Vercel deployment |
|---|---|
| ![CloudWatch deployment logs](images/cloudwatch.png) | ![Successful Vercel deployment](images/vercel.png) |

## Local development

Prerequisites: Python 3.11+, Node.js 18+, a reachable Qdrant instance, and AWS credentials with access to the configured Bedrock model. Embedding and reranking models are downloaded on first use; CUDA is recommended.

1. Configure backend settings in `server/.env` (start from [`server/.env.example`](server/.env.example)). At minimum set `QDRANT_URL`, `QDRANT_API_KEY` when required, and `AWS_REGION`.
2. Start the backend:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r server/requirements.txt
   cd server
   PORT=8000 python server_app.py
   ```

3. In another terminal, start the UI:

   ```bash
   cd ui
   npm ci
   cp .env.example .env
   npm start
   ```

Open `http://localhost:3000`. Local UI configuration points to the backend at `http://localhost:8000`. See [deployment and operations](docs/deployment.md) for environment variables, API examples, and production setup.

## Limitations

- Only public GitHub repositories are supported.
- Session metadata, progress, and BM25 state are process-local; the reference service uses one backend worker.
- Indexing is on demand through an in-process background task; large repositories take longer to parse and embed.
- Session IDs scope requests but do not authenticate users. IAM authentication is enforced only when the API Gateway path is provisioned and enabled; Redis caching and incremental indexing remain unimplemented.
- The system does not construct a call graph or dependency graph.

## Project documentation

- [Evaluation methodology and commands](docs/evaluation.md)
- [Architecture and design decisions](docs/architecture.md)
- [Measured performance and trade-offs](docs/performance.md)
- [Deployment and operations guide](docs/deployment.md)
- [Backend configuration example](server/.env.example)
- [Frontend configuration example](ui/.env.example)
