# qdrant-bge-stack

Local Makefile-driven RAG stack for local deployment:

- [Qdrant](https://qdrant.tech/) vector store
- vLLM embedding service ([BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) by default)
- vLLM reranker service ([BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) by default)
- Python CLI for ingest/query (no web UI in v1)

## What this repo includes

- Makefile targets to run all services with plain `docker run` (no Docker Compose)
- JSONL ingestion flow for `respkit` chunk manifests
- Dense retrieval + optional rerank flow returning cited chunks
- Example config files and sample manifest files
- Minimal Qdrant collection initialization helper
- Manifest contract docs and operational runbook

## Architecture

```text
respkit chunk manifest (JSONL)
    -> ingest CLI
        -> manifest validation
        -> embedding service
        -> Qdrant upsert

query text
    -> query CLI
        -> embedding service
        -> dense retrieval from Qdrant
        -> optional rerank service
        -> final cited results
```

## Quick setup

1. Ensure required model directories exist on the host:

- `/data/models/BAAI/bge-m3` ([model](https://huggingface.co/BAAI/bge-m3))
- `/data/models/BAAI/bge-reranker-v2-m3` ([model](https://huggingface.co/BAAI/bge-reranker-v2-m3))

2. Copy and edit environment overrides (optional):

```bash
cp .env.example .env
# edit to match your paths/ports
```

Keep `RERANK_URL` and/or `RERANKER_URL` aligned, and set either `RERANK_MODEL`
or `RERANKER_MODEL_NAME` for reranking.

3. Install python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

4. Pull/update images (optional, only if you intentionally want to refresh local cache):

```bash
make pull-images
```

For fully local operation with no network model/pull dependency:

- Set `DOCKER_PULL_POLICY=never`
- Keep model weights under `/data/models/BAAI/...`
- Use `QDRANT_IMAGE=qdrant/qdrant:v1.17` ([Docker Hub](https://hub.docker.com/r/qdrant/qdrant))
- Load from `.env` copied from `.env.example`

5. Optional: install package entrypoint:

```bash
python -m pip install -e .
qdrant-bge-stack --help
```

The project is distributed under the `MIT` license (`LICENSE`).

## Start services

```bash
make qdrant-run         # starts Qdrant on localhost:6333
make embed-run          # starts embedding service on localhost:8010
make rerank-run         # starts reranker service on localhost:8011
# both vLLM services default to GPU 0 and low memory utilization
# (for the common local case, you do not need to set GPU=0 manually)
# or all together
make stack-up
```

Override a service GPU explicitly:

```bash
EMBED_GPU=1 make embed-run
RERANK_GPU=1 make rerank-run
```

You can also set a global default with:

```bash
GPU=1 make stack-up
```

Override memory utilization explicitly:

```bash
EMBEDDING_GPU_MEM_UTIL=0.35 make embed-run
RERANKER_GPU_MEM_UTIL=0.35 make rerank-run
```

(`EMBED_GPU`/`RERANK_GPU` fall back to `GPU` when not set).

Each service is started with bind mounts and a dedicated container name.
Embedding model mount default: `/data/models/BAAI/bge-m3`
Reranker model mount default: `/data/models/BAAI/bge-reranker-v2-m3`
Models are served with vLLM pooling runner; embedding uses:

```bash
--runner pooling --hf-overrides '{"architectures": ["BgeM3EmbeddingModel"]}' --enforce-eager --no-enable-prefix-caching
```
Reranker is served with:

```bash
--runner pooling --enforce-eager --no-enable-prefix-caching
```

Note: on `vllm/vllm-openai:latest` (current stack default), `--task` is not accepted by `vllm serve`; keep service startup with no explicit task flag and set `EMBED_TASK`/`RERANK_TASK` only on images that require it.

Expected startup order for first-time run:

```bash
make qdrant-run
make embed-run
make rerank-run
make init-qdrant
make smoke-test
```

To stop all services:

```bash
make stack-down
```

Legacy target names are supported:
`make start-qdrant`, `make start-embedder`, `make start-reranker`,
`make stop-all`, `make start-all`, `make stop-all`, etc.

## Configure collection

```bash
make init-qdrant
```

Collection definitions come from:

- `configs/qdrant/collections.json`
- `configs/app/qdrant.toml`

## Ingest a manifest

```bash
make ingest-manifest
```

If you already set `MANIFEST_PATH` in `.env`, this will use that path. Otherwise it defaults to `data/manifests/sample_manifest.jsonl`.

Manifest format is chunk-level JSONL with required fields (see full contract below):

- `doc_id`, `chunk_id`, `chunk_index`
- `source_path`, `title`, `document_type`, `date`
- `tags`, `entities`
- `canonical_text`, `display_excerpt`
- `char_start`, `char_end`
- `metadata` (optional object)

## Query

Use `QUERY` to run retrieval + optional rerank:

```bash
make query QUERY="What is the summary of these documents?"
```

Override top-k values:

```bash
make query QUERY="..." RETRIEVAL_TOP_K=50 FINAL_TOP_K=10
```

Outputs are JSON by default with citation payload included for each chunk.

You can also run the CLI directly:

```bash
PYTHONPATH=src python3 -m qdrant_bge_stack.cli query --config configs/app/query.toml --query "..."
qdrant-bge-stack query --config configs/app/query.toml --query "..."
```

## Smoke test

```bash
make smoke-test
```

or:

```bash
python3 scripts/smoke_test.py --config configs/app/query.toml
```

Smoke output is one of:

```text
qdrant=ok|fail
embedding=ok|fail
reranker=ok|fail
```

`make smoke-test` includes startup wait loops for vLLM services, since `/health` can return connection resets during initial model warmup on first boot.

Example query:

```bash
make query QUERY="What evidence is in this corpus about compensation terms?"
```

## Debug service state

```bash
make stack-down
make qdrant-run
make embed-run
docker ps -a
docker inspect qdrant-bge-stack-embedder --format '{{.State.Status}} {{.State.ExitCode}} {{.State.Error}}'
make embed-status
make embed-shell-log
curl -v http://localhost:8010/health
# /health may return connection reset until model warmup completes (~60-120s)

make rerank-run
docker inspect qdrant-bge-stack-reranker --format '{{.State.Status}} {{.State.ExitCode}} {{.State.Error}}'
make rerank-status
make rerank-shell-log
curl -v http://localhost:8011/health
# /health may return connection reset until model warmup completes (~60-120s)
```

To pass container-level env for a focused diagnostic (e.g. legacy vLLM engine), use:

```bash
VLLM_RUNTIME_ENV='-e VLLM_USE_V1=0' make embed-run
VLLM_RUNTIME_ENV='-e VLLM_USE_V1=0' make rerank-run
```

and rerun the same inspect/log/health checks.

## Manifest contract

- Required fields: `doc_id`, `chunk_id`, `chunk_index`, `source_path`, `title`,
  `document_type`, `date`, `tags`, `entities`, `canonical_text`, `display_excerpt`,
  `char_start`, `char_end`
- `metadata` is optional and must be an object if provided
- duplicate `chunk_id` values are rejected during ingest

See [`docs/manifest_contract.md`](docs/manifest_contract.md) for the full schema and validation behavior.

## Caveats for vLLM serving

Local reranking caveat:

- If a vLLM reranker image serves ranking under `/rerank` instead of `/v1/rerank`, the Python client already probes both and will still function as long as the request payload is valid.
- If embedding/rerank endpoints fail to answer, validate runtime GPU availability and local model mount permissions before checking networking.
- For strict local-only mode, keep `DOCKER_PULL_POLICY=never` and ensure qdrant image/model paths exist on disk.
- If ingestion fails with vector-size errors, match `QDRANT_VECTOR_SIZE` to model output dimensions.
- If services are unreachable, run `make health` and confirm Docker containers are running.

Exact smoke sequence:

```bash
make setup
make qdrant-run
make embed-run
make rerank-run
make init-qdrant
make smoke-test
```

## Environment knobs

Common overrides include:

- `QDRANT_URL`, `QDRANT_COLLECTION_NAME`, `QDRANT_API_KEY`
- `QDRANT_VECTOR_NAME`, `QDRANT_VECTOR_SIZE`, `QDRANT_DISTANCE`
- `EMBEDDING_URL`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_API_KEY`, `EMBED_TASK`
- `RERANK_URL` or `RERANKER_URL`, `RERANK_MODEL` or `RERANKER_MODEL_NAME`, `RERANKER_API_KEY`, `RERANK_ENDPOINT`
- `GPU`, `EMBED_GPU`, `RERANK_GPU`
- `EMBEDDING_GPU_MEM_UTIL`, `RERANKER_GPU_MEM_UTIL` (default `0.25` each)
- `EMBED_TASK`, `RERANK_TASK` (optional; set when your vLLM image requires `--task`)
- `MANIFEST_PATH`, `INGEST_CONFIG`, `QUERY_CONFIG`, `QDRANT_INIT_CONFIG`
- `RETRIEVAL_TOP_K`, `FINAL_TOP_K`, `RERANK_TOP_N`
- `EMBEDDING_MODEL_PATH`, `RERANKER_MODEL_PATH`, `CACHE_DIR`

## Clean

```bash
make stack-down  # stop all containers
make logs-qdrant # follow qdrant logs
make logs-embedder # follow embedder logs
make logs-reranker # follow reranker logs
make health      # service checks
```

Recommended hygiene before commit:

```bash
make clean
python3 -m compileall -q src scripts
```
