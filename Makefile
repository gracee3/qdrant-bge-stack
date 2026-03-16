# qdrant-bge-stack
# Makefile-driven local RAG stack: Qdrant + vLLM BGE embedding + reranker

ifneq (,$(wildcard .env))
include .env
export
endif

# ── Tooling ────────────────────────────────────────
PYTHON ?= python3
PROJECT_ROOT := $(shell pwd)
PYTHONPATH := $(PROJECT_ROOT)/src
DOCKER_NETWORK ?= qdrant-bge-stack
DOCKER_PULL_POLICY ?= never
DOCKER_RESTART_POLICY ?= no
ifeq ($(strip $(DOCKER_PULL_POLICY)),if_not_present)
DOCKER_PULL_POLICY_EFFECTIVE := missing
else
DOCKER_PULL_POLICY_EFFECTIVE := $(DOCKER_PULL_POLICY)
endif

# ── Runtime flags / GPU assignment ─────────────────
GPU ?= 0
EMBED_GPU ?= $(GPU)
RERANK_GPU ?= $(GPU)

EMBED_GPU_FLAG :=
ifeq ($(strip $(EMBED_GPU)),all)
EMBED_GPU_FLAG := --gpus all
else ifneq ($(strip $(EMBED_GPU)),)
EMBED_GPU_FLAG := --gpus "device=$(EMBED_GPU)"
endif

RERANK_GPU_FLAG :=
ifeq ($(strip $(RERANK_GPU)),all)
RERANK_GPU_FLAG := --gpus all
else ifneq ($(strip $(RERANK_GPU)),)
RERANK_GPU_FLAG := --gpus "device=$(RERANK_GPU)"
endif

# ── Qdrant service ───────────────────────────────
QDRANT_IMAGE ?= qdrant/qdrant:v1.17
QDRANT_CONTAINER ?= qdrant-bge-stack-qdrant
QDRANT_PORT ?= 6333
QDRANT_DATA_DIR ?= $(PROJECT_ROOT)/data/qdrant
QDRANT_STORAGE_MOUNT := $(QDRANT_DATA_DIR):/qdrant/storage

# ── vLLM embedding service ───────────────────────
VLLM_IMAGE ?= vllm/vllm-openai:latest
VLLM_RUNTIME_ENV ?=
EMBEDDING_CONTAINER ?= qdrant-bge-stack-embedder
EMBED_MODEL_DIR ?= /data/models/BAAI/bge-m3
EMBEDDING_MODEL_PATH ?= $(EMBED_MODEL_DIR)
EMBEDDING_MODEL_NAME ?= BAAI/bge-m3
VLLM_PORT_EMBED ?= 8010
EMBEDDING_PORT ?= $(VLLM_PORT_EMBED)
EMBEDDING_RUNNER ?= pooling
EMBED_HF_OVERRIDES ?= {"architectures": ["BgeM3EmbeddingModel"]}
EMBEDDING_MAX_MODEL_LEN ?= 8192
EMBEDDING_MAX_NUM_SEQS ?= 4
EMBEDDING_GPU_MEM_UTIL ?= 0.25
EMBEDDING_TP_SIZE ?= 1
EMBED_EXTRA_ARGS ?=
EMBED_EXTRA_ARGS += --enforce-eager --no-enable-prefix-caching
EMBEDDING_EXTRA_ARGS ?= --dtype auto
# vLLM OpenAI image v0.17 flags `--task` as unsupported; keep empty unless explicitly needed.
EMBED_TASK ?=
ifneq ($(strip $(EMBED_TASK)),)
EMBED_TASK_FLAG := --task $(EMBED_TASK)
else
EMBED_TASK_FLAG :=
endif

# ── vLLM reranker service ────────────────────────
RERANKER_CONTAINER ?= qdrant-bge-stack-reranker
RERANK_MODEL_DIR ?= /data/models/BAAI/bge-reranker-v2-m3
RERANKER_MODEL_PATH ?= $(RERANK_MODEL_DIR)
RERANKER_MODEL_NAME ?= BAAI/bge-reranker-v2-m3
VLLM_PORT_RERANK ?= 8011
RERANKER_PORT ?= $(VLLM_PORT_RERANK)
RERANKER_RUNNER ?= pooling
RERANKER_MAX_MODEL_LEN ?= 8192
RERANKER_MAX_NUM_SEQS ?= 4
RERANKER_GPU_MEM_UTIL ?= 0.25
RERANKER_TP_SIZE ?= 1
RERANK_EXTRA_ARGS ?=
RERANK_EXTRA_ARGS += --enforce-eager --no-enable-prefix-caching
RERANKER_EXTRA_ARGS ?= --dtype auto
# vLLM OpenAI image v0.17 flags `--task` as unsupported; keep empty unless explicitly needed.
RERANK_TASK ?=
ifneq ($(strip $(RERANK_TASK)),)
RERANK_TASK_FLAG := --task $(RERANK_TASK)
else
RERANK_TASK_FLAG :=
endif

# Optional shared cache for model weights.
CACHE_DIR ?= $(PROJECT_ROOT)/data/cache

# ── App CLI defaults ──────────────────────────────
INGEST_CONFIG ?= $(PROJECT_ROOT)/configs/app/ingest.toml
QUERY_CONFIG ?= $(PROJECT_ROOT)/configs/app/query.toml
QDRANT_INIT_CONFIG ?= $(PROJECT_ROOT)/configs/app/qdrant.toml
MANIFEST_PATH ?= $(PROJECT_ROOT)/data/manifests/sample_manifest.jsonl
RETRIEVAL_TOP_K ?= 20
FINAL_TOP_K ?= 5
SMOKE_CONFIG ?= $(QUERY_CONFIG)
QUERY ?= 

.PHONY: help setup build-images pull-images \
	start-qdrant start-embedder start-reranker start-all \
	stop-qdrant stop-embedder stop-reranker stop-all \
	logs-qdrant logs-embedder logs-reranker logs \
	embed-status rerank-status embed-inspect rerank-inspect \
	embed-shell-log rerank-shell-log \
	health health-qdrant health-embedder health-reranker \
	init-qdrant ingest query smoke check clean \
	qdrant-run qdrant-stop qdrant-logs \
	embed-run embed-stop embed-logs \
	rerank-run rerank-stop rerank-logs \
	stack-up stack-down smoke-test ingest-manifest

help:
	@printf "qdrant-bge-stack\n"
	@printf "  make setup                Create local data directories\n"
	@printf "  make pull-images             Pull docker images\n"
	@printf "  make qdrant-run              Start Qdrant (bind mount: $(QDRANT_DATA_DIR)->/qdrant/storage)\n"
	@printf "  make embed-run               Start vLLM embedding server\n"
	@printf "  make rerank-run              Start vLLM reranker server\n"
	@printf "  make stack-up                Start all services\n"
	@printf "  make qdrant-stop             Stop Qdrant container\n"
	@printf "  make embed-stop              Stop vLLM embedding container\n"
	@printf "  make rerank-stop             Stop vLLM reranker container\n"
	@printf "  make stack-down              Stop all stack containers\n"
	@printf "  make health                  Check all service health endpoints\n"
	@printf "  make init-qdrant             Initialize Qdrant collections\n"
	@printf "  make ingest-manifest         Ingest $(MANIFEST_PATH) into Qdrant\n"
	@printf "  make query QUERY=...         Run query\n"
	@printf "  make smoke-test              Run stack smoke checks\n"
	@printf "  make check                   Compile modules + validate CLI entrypoints\n"
	@printf "\n"
	@printf "  make embed-status            Inspect vLLM embedding container status\n"
	@printf "  make rerank-status           Inspect vLLM reranker container status\n"
	@printf "  make embed-inspect           Show full vLLM embedding inspect JSON\n"
	@printf "  make rerank-inspect          Show full vLLM reranker inspect JSON\n"
	@printf "  make embed-shell-log         Dump vLLM embedding logs\n"
	@printf "  make rerank-shell-log        Dump vLLM reranker logs\n"
	@printf "\n"
	@printf "Legacy targets (still supported):\n"
	@printf "  make start-qdrant  -> qdrant-run\n"
	@printf "  make start-embedder -> embed-run\n"
	@printf "  make start-reranker -> rerank-run\n"
	@printf "  make stop-qdrant   -> qdrant-stop\n"
	@printf "  make stop-embedder -> embed-stop\n"
	@printf "  make stop-reranker -> rerank-stop\n"
	@printf "  make start-all     -> stack-up\n"
	@printf "  make stop-all      -> stack-down\n"
	@printf "  make ingest        -> ingest-manifest\n"
	@printf "  make smoke         -> smoke-test\n"

setup:
	mkdir -p $(QDRANT_DATA_DIR) $(CACHE_DIR)
	mkdir -p $(PROJECT_ROOT)/data/manifests

build-images:
	docker pull $(QDRANT_IMAGE)
	docker pull $(VLLM_IMAGE)

pull-images: build-images

qdrant-run: setup
	docker network inspect $(DOCKER_NETWORK) >/dev/null 2>&1 || docker network create $(DOCKER_NETWORK)
	docker stop $(QDRANT_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(QDRANT_CONTAINER) >/dev/null 2>&1 || true
	docker run -d \
		--name $(QDRANT_CONTAINER) \
		--network $(DOCKER_NETWORK) \
		-p $(QDRANT_PORT):6333 \
		-v $(QDRANT_STORAGE_MOUNT) \
		--restart $(DOCKER_RESTART_POLICY) \
		--pull $(DOCKER_PULL_POLICY_EFFECTIVE) \
		$(QDRANT_IMAGE)

embed-run: setup
	docker network inspect $(DOCKER_NETWORK) >/dev/null 2>&1 || docker network create $(DOCKER_NETWORK)
	docker stop $(EMBEDDING_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(EMBEDDING_CONTAINER) >/dev/null 2>&1 || true
	docker run -d \
		--name $(EMBEDDING_CONTAINER) \
		--network $(DOCKER_NETWORK) \
		$(EMBED_GPU_FLAG) \
		--ipc=host \
		--restart $(DOCKER_RESTART_POLICY) \
		--pull $(DOCKER_PULL_POLICY_EFFECTIVE) \
		-p $(VLLM_PORT_EMBED):8000 \
		-v $(EMBEDDING_MODEL_PATH):/model:ro \
		-v $(CACHE_DIR):/root/.cache \
		$(VLLM_RUNTIME_ENV) \
		$(VLLM_IMAGE) \
		/model \
		--served-model-name $(EMBEDDING_MODEL_NAME) \
		--runner $(EMBEDDING_RUNNER) \
		--hf-overrides '$(EMBED_HF_OVERRIDES)' \
		$(EMBED_TASK_FLAG) \
		--host 0.0.0.0 \
		--port 8000 \
		--gpu-memory-utilization $(EMBEDDING_GPU_MEM_UTIL) \
		--max-model-len $(EMBEDDING_MAX_MODEL_LEN) \
		--tensor-parallel-size $(EMBEDDING_TP_SIZE) \
		--max-num-seqs $(EMBEDDING_MAX_NUM_SEQS) \
		$(EMBEDDING_EXTRA_ARGS) \
		$(EMBED_EXTRA_ARGS)

rerank-run: setup
	docker network inspect $(DOCKER_NETWORK) >/dev/null 2>&1 || docker network create $(DOCKER_NETWORK)
	docker stop $(RERANKER_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(RERANKER_CONTAINER) >/dev/null 2>&1 || true
	docker run -d \
		--name $(RERANKER_CONTAINER) \
		--network $(DOCKER_NETWORK) \
		$(RERANK_GPU_FLAG) \
		--ipc=host \
		--restart $(DOCKER_RESTART_POLICY) \
		--pull $(DOCKER_PULL_POLICY_EFFECTIVE) \
		-p $(VLLM_PORT_RERANK):8000 \
		-v $(RERANKER_MODEL_PATH):/model:ro \
		-v $(CACHE_DIR):/root/.cache \
		$(VLLM_RUNTIME_ENV) \
		$(VLLM_IMAGE) \
		/model \
		--served-model-name $(RERANKER_MODEL_NAME) \
		--runner $(RERANKER_RUNNER) \
		$(RERANK_TASK_FLAG) \
		--host 0.0.0.0 \
		--port 8000 \
		--gpu-memory-utilization $(RERANKER_GPU_MEM_UTIL) \
		--max-model-len $(RERANKER_MAX_MODEL_LEN) \
		--tensor-parallel-size $(RERANKER_TP_SIZE) \
		--max-num-seqs $(RERANKER_MAX_NUM_SEQS) \
		$(RERANKER_EXTRA_ARGS) \
		$(RERANK_EXTRA_ARGS)

stack-up: qdrant-run embed-run rerank-run

# Backward-compatible alias targets
start-qdrant: qdrant-run
start-embedder: embed-run
start-reranker: rerank-run
start-all: stack-up

qdrant-stop:
	docker stop $(QDRANT_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(QDRANT_CONTAINER) >/dev/null 2>&1 || true

embed-stop:
	docker stop $(EMBEDDING_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(EMBEDDING_CONTAINER) >/dev/null 2>&1 || true

rerank-stop:
	docker stop $(RERANKER_CONTAINER) >/dev/null 2>&1 || true
	docker rm $(RERANKER_CONTAINER) >/dev/null 2>&1 || true

stack-down: qdrant-stop embed-stop rerank-stop

# Backward-compatible aliases
stop-qdrant: qdrant-stop
stop-embedder: embed-stop
stop-reranker: rerank-stop
stop-all: stack-down

embed-logs:
	docker logs -f $(EMBEDDING_CONTAINER)

rerank-logs:
	docker logs -f $(RERANKER_CONTAINER)

qdrant-logs:
	docker logs -f $(QDRANT_CONTAINER)

# Backward-compatible aliases
logs-qdrant: qdrant-logs
logs-embedder: embed-logs
logs-reranker: rerank-logs

embed-status:
	docker ps -a --filter name=$(EMBEDDING_CONTAINER) --format "table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Ports}}"

rerank-status:
	docker ps -a --filter name=$(RERANKER_CONTAINER) --format "table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Ports}}"

embed-inspect:
	docker inspect $(EMBEDDING_CONTAINER)

rerank-inspect:
	docker inspect $(RERANKER_CONTAINER)

embed-shell-log:
	docker logs $(EMBEDDING_CONTAINER)

rerank-shell-log:
	docker logs $(RERANKER_CONTAINER)

health-qdrant:
	@curl -sf http://localhost:$(QDRANT_PORT)/collections >/dev/null && echo "qdrant: ok" || echo "qdrant: fail"

health-embedder:
	@curl -sf http://localhost:$(VLLM_PORT_EMBED)/health >/dev/null && echo "embedder: ok" || echo "embedder: fail"

health-reranker:
	@curl -sf http://localhost:$(VLLM_PORT_RERANK)/health >/dev/null && echo "reranker: ok" || echo "reranker: fail"

health: health-qdrant health-embedder health-reranker

init-qdrant:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m qdrant_bge_stack.cli init-qdrant --config $(QDRANT_INIT_CONFIG)
ingest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m qdrant_bge_stack.cli ingest --config $(INGEST_CONFIG) --manifest $(MANIFEST_PATH)

query:
	@if [ -z "$(QUERY)" ]; then \
		echo "Please pass QUERY=\"...\""; \
		exit 1; \
	fi
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m qdrant_bge_stack.cli query --config $(QUERY_CONFIG) --query "$(QUERY)" --retrieval-top-k $(RETRIEVAL_TOP_K) --final-top-k $(FINAL_TOP_K)

smoke-test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/smoke_test.py --config $(SMOKE_CONFIG)

smoke: smoke-test
ingest-manifest: ingest

check:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m compileall -q src scripts
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m qdrant_bge_stack.cli --help >/dev/null

clean:
	find src scripts -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete 2>/dev/null || true
