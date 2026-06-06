# llama-server manager

A lightweight, zero-dependency web UI to manage [llama.cpp](https://github.com/ggerganov/llama.cpp)'s `llama-server`.

## Features

- **Model picker** — auto-discovers `.gguf` files from local dirs & Hugging Face cache
- **Launch config** — host, port, context size, GPU layers, extra flags (persisted in localStorage)
- **Live logs** — Server-Sent Events with auto-scroll
- **Status pill** — stopped → loading → running with PID & uptime
- **Zero dependencies** — Python stdlib + vanilla HTML/JS

## Quick start

```bash
cd ~/projects/llama-server-manager
python3 server.py
```

Your browser will open automatically at `http://127.0.0.1:8770`.

## Requirements

- Python 3.10+
- `llama-server` binary at `~/projects/llama.cpp/build/bin/llama-server`
- Models in one of:
  - `~/projects/llama.cpp/models/`
  - `~/llms/`
  - `~/.cache/huggingface/`

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/api/status` | `{running, ready, pid, uptime}` |
| `GET` | `/api/models` | `{models: [{name, path, size_M, dir}]}` |
| `POST` | `/api/start` | `{model, host, port, ctx_size, n_gpu_layers, extra}` |
| `POST` | `/api/stop` | Terminate child process |
| `GET` | `/api/logs/stream` | SSE log stream |

## License

MIT
