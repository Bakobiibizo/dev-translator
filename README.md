# dev-translator

Production-oriented translation API built around Hugging Face SeamlessM4Tv2. The deployment preserves the ARM64/NGC path that was proven on NVIDIA hardware and also supplies a portable CPU image.

## API contract

- `GET /health` — process liveness (does not imply the model is loaded)
- `GET /ready` — model-aware readiness; returns 503 while loading
- `POST /warm` — explicitly load the model
- `POST /translate` — `{ "text", "source_lang", "target_lang" }` → `{ "text" }`
- `POST /translate/advanced` — all text/speech task modes
- `POST /translate/audio` — multipart speech-to-text upload
- `POST /jobs`, `GET /jobs/{id}` — asynchronous jobs for long requests
- `POST /modules/translation/process` — retained legacy translation-frontend contract
- `GET /languages` — supported language/capability matrix

Set `API_KEY` to require `X-API-Key` on mutation and job endpoints. Set `CORS_ORIGINS` to a comma-separated allowlist. Request and upload limits are configured with `MAX_INPUT_LENGTH` and `MAX_REQUEST_BYTES`.

## Run

The model is roughly 9 GB, so both profiles mount the host Hugging Face cache rather than redownloading it.

```bash
HF_CACHE_PATH="$HOME/.cache/huggingface" docker compose up --build translator

# NVIDIA, including the ARM64 NGC deployment:
HF_CACHE_PATH="$HOME/.cache/huggingface" docker compose --profile nvidia up --build translator-nvidia
```

The API is available on `http://localhost:7104`. CPU inference is supported but substantially slower. Override `MODEL_NAME`, `DEVICE`, and `TORCH_DTYPE` as needed.

```bash
curl http://localhost:7104/ready
curl -X POST http://localhost:7104/translate \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-key' \
  -d '{"text":"Hello world","source_lang":"eng","target_lang":"spa"}'
```

## Development

API tests use a fake engine and never download model weights:

```bash
cd backend
uv sync --extra dev
uv run ruff check seamless_api tests
uv run pytest
```

Model downloads are performed only by the runtime when `PRELOAD_MODEL=true` (the default). Use `PRELOAD_MODEL=false` for a fast process start, then call `/warm` when ready.
