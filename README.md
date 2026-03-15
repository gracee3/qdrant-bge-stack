# qdrant-bge-stack

Local Makefile-driven RAG stack for local deployment:

- Qdrant vector store
- vLLM embedding service (`BAAI/bge-m3` by default)
- vLLM reranker service (`BAAI/bge-reranker-v2-m3` by default)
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

- `/data/models/BAAI/bge-m3`
- `/data/models/BAAI/bge-reranker-v2-m3`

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

4. Build/update images:

```bash
make pull-images
```

5. Optional: install package entrypoint:

```bash
python -m pip install -e .
qdrant-bge-stack --help
```

## Start services

```bash
make start-qdrant       # starts Qdrant on localhost:6333
make start-embedder     # starts embedding service on localhost:8001
make start-reranker     # starts reranker service on localhost:8002
# or all together
make start-all
```

Each service is started with bind mounts and a dedicated container name.
Embedding model mount default: `/data/models/BAAI/bge-m3`
Reranker model mount default: `/data/models/BAAI/bge-reranker-v2-m3`

To stop all services:

```bash
make stop-all
```

## Configure collection

```bash
make init-qdrant
```

Collection definitions come from:

- `configs/qdrant/collections.json`
- `configs/app/qdrant.toml`

## Ingest a manifest

```bash
make ingest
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
make smoke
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

## Manifest contract

- Required fields: `doc_id`, `chunk_id`, `chunk_index`, `source_path`, `title`,
  `document_type`, `date`, `tags`, `entities`, `canonical_text`, `display_excerpt`,
  `char_start`, `char_end`
- `metadata` is optional and must be an object if provided
- duplicate `chunk_id` values are rejected during ingest

See [`docs/manifest_contract.md`](docs/manifest_contract.md) for the full schema and validation behavior.

## Troubleshooting

- If startup is slow or fails, confirm GPU args and model-path readability (`EMBEDDING_MODEL_PATH`, `RERANKER_MODEL_PATH`).
- If rerank is not effective, verify `RERANKER_TASK=score` and `RERANK_ENDPOINT` (defaults to `/v1/rerank`).
- If ingestion fails with vector-size errors, match `QDRANT_VECTOR_SIZE` to model output dimensions.
- If services are unreachable, run `make health` and confirm Docker containers are running.

## Environment knobs

Common overrides include:

- `QDRANT_URL`, `QDRANT_COLLECTION_NAME`, `QDRANT_API_KEY`
- `QDRANT_VECTOR_NAME`, `QDRANT_VECTOR_SIZE`, `QDRANT_DISTANCE`
- `EMBEDDING_URL`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_API_KEY`
- `RERANK_URL` or `RERANKER_URL`, `RERANK_MODEL` or `RERANKER_MODEL_NAME`, `RERANKER_API_KEY`, `RERANK_ENDPOINT`
- `MANIFEST_PATH`, `INGEST_CONFIG`, `QUERY_CONFIG`, `QDRANT_INIT_CONFIG`
- `RETRIEVAL_TOP_K`, `FINAL_TOP_K`, `RERANK_TOP_N`
- `EMBEDDING_MODEL_PATH`, `RERANKER_MODEL_PATH`, `CACHE_DIR`

## Clean

```bash
make stop-all    # stop all containers
make logs-*      # follow logs
make health      # service checks
```

Recommended hygiene before commit:

```bash
make clean
python3 -m compileall -q src scripts
```
