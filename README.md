# llama-server manager

A lightweight, zero-dependency web UI to manage [llama.cpp](https://github.com/ggerganov/llama.cpp)'s `llama-server`.

## Features

- **Model library** — browse, download, and delete `.gguf` models independently of the server
  - Search & download from Hugging Face (requires `pip install huggingface_hub`)
  - Delete local models with one click
  - Live download progress tracking
- **Model picker** — auto-discovers `.gguf` files from local dirs & Hugging Face cache
- **Launch config** — host, port, context size, GPU layers, extra flags (persisted in localStorage)
- **Live logs** — Server-Sent Events with auto-scroll
- **Status pill** — stopped → loading → running with PID & uptime
- **Zero dependencies** — Python stdlib + vanilla HTML/JS (optional: `huggingface_hub`)

## Quick start

```bash
cd ~/projects/llama-server-manager
uv sync
uv run python server.py
```

Your browser will open automatically at `http://127.0.0.1:8770`.

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) for dependency management
- `llama-server` binary at `~/projects/llama.cpp/build/bin/llama-server`
- Models in one of:
  - `~/projects/llama.cpp/models/`
  - `~/llms/`
  - `~/.cache/huggingface/`

## Optional: Download models from Hugging Face

```bash
uv pip install ".[download]"
```

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/api/status` | `{running, ready, pid, uptime}` |
| `GET` | `/api/models` | `{models: [{name, path, size_M, dir}]}` |
| `GET` | `/api/models/search?q=...` | Search HF models `{results: [...]}` |
| `POST` | `/api/download` | `{model_id}` → start download |
| `POST` | `/api/download/status` | `{model_id}` → download status |
| `POST` | `/api/download/cancel` | `{model_id}` → cancel download |
| `POST` | `/api/models/delete` | `{path}` → delete model file |
| `POST` | `/api/start` | `{model, host, port, ctx_size, n_gpu_layers, extra}` |
| `POST` | `/api/stop` | Terminate child process |
| `GET` | `/api/logs/stream` | SSE log stream |

## License

MIT
