# Flux Assistant Stack

This folder contains the Docker Compose setup for the Flux Dashboards app (`dash` service) plus the assistant API (`llm` service). It expects the `flux-notebooks` repo to live as a sibling directory so the Dash app code and data can be mounted in.

## Prerequisites
- Docker and Docker Compose (v2)
- An OpenAI API key (for the `llm` service)
- The `flux-notebooks` repo checked out next to this folder:
  ```
  /path/to/workdir/
  ├─ flux-notebooks/
  └─ flux-assistant/   <-- you are here
  ```

## Data inputs (mounted by Compose)
- BIDS dataset: `../flux-notebooks/superdemo_real` → mounted read-only at `/data/superdemo_real`
- REDCap CSVs: `../flux-notebooks/data/redcap` → mounted read-only at `/data/redcap`
- BIDS root for LLM: `../flux-notebooks/superdemo_real/bids` → mounted read-only at `/bids`

If your data live elsewhere, adjust the volume paths and `FLUX_DATASET_ROOT`/`FLUX_REDCAP_ROOT` env vars in `docker-compose.yml` accordingly.

## Environment
Create a `.env` file in `flux-assistant/` with your API key:
```
OPENAI_API_KEY=sk-...
```
Optional (defaults shown):
```
OPENAI_MODEL=gpt-4o-mini        # override the default LLM model
OPENAI_ALLOWED_MODELS=gpt-5,gpt-5-mini,gpt-4o,gpt-4o-mini,gpt-4.1,gpt-4.1-mini
```

## Quick start
```bash
cd flux-assistant
docker compose up -d --build
```
- Dash app: http://localhost:8050
- Assistant API: http://localhost:8081

## Services
- `dash`: runs the Dash web app from `flux-notebooks/app.py`
  - Env: `FLUX_DATASET_ROOT=/data/superdemo_real`, `FLUX_REDCAP_ROOT=/data/redcap`, `LLM_API_URL=http://llm:8081/chat`
  - Volumes: mounts dataset and REDCap CSVs read-only
- `llm`: FastAPI assistant server using OpenAI
  - Requires `OPENAI_API_KEY`
  - Volumes: mounts BIDS data at `/bids`; uses a named volume `rag_index` for embeddings/cache

## Common tweaks
- Point to different data:
  - Update `FLUX_DATASET_ROOT` and `FLUX_REDCAP_ROOT` in `docker-compose.yml`
  - Update the corresponding volume host paths
- Rebuild after code changes: `docker compose build dash llm`
- Restart only Dash: `docker compose restart dash`

## Troubleshooting
- REDCap errors (e.g., “No site CSVs found”): confirm `../flux-notebooks/data/redcap` exists and is mounted; adjust `FLUX_REDCAP_ROOT` if you moved it.
- Missing BIDS data: ensure `../flux-notebooks/superdemo_real` exists and has `bids/` inside.
- Logs:
  ```bash
  docker compose logs -f dash
  docker compose logs -f llm
  ```
- Port conflicts: change `ports` in `docker-compose.yml` (e.g., `8051:8050`) and reload.

## Development notes
- The Dash container can be pointed at a live code checkout by uncommenting the bind mount in `docker-compose.yml`:
  ```yaml
  # - ../flux-notebooks:/app
  ```
  Rebuild is not needed when this mount is active; just restart the container.
- To regenerate or inspect the LLM RAG index, see `llm/index_builder.py`. The default `rag_index` named volume persists across restarts.

