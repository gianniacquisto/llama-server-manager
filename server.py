#!/usr/bin/env python3
"""llama-server manager — zero-dependency stdlib HTTP server + process controller."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# ── paths ──────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_SERVER = os.path.expanduser("~/projects/llama.cpp/build/bin/llama-server")
MODEL_DIRS = [
    os.path.expanduser("~/projects/llama.cpp/models"),
    os.path.expanduser("~/llms"),
    os.path.expanduser("~/.cache/huggingface"),
]
RING_SIZE = 2000  # log lines kept in memory
MIN_MODEL_SIZE = 50 * 1024 * 1024  # 50 MB
HOST = "127.0.0.1"
PORT = 8770

# ── ring buffer ────────────────────────────────────────────────────────────────
class RingBuffer:
    def __init__(self, maxlen: int = RING_SIZE):
        self._buf = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, line: str):
        with self._lock:
            self._buf.append(line.rstrip("\n\r"))

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._buf)

    def append_new(self, lines: list[str]) -> list[str]:
        """Return only lines not yet in buffer; add them."""
        with self._lock:
            # find the longest suffix already present
            overlap = 0
            buf = self._buf
            for i, line in enumerate(lines):
                if buf and buf[-1] == line:
                    overlap = i + 1
                else:
                    break
            new = lines[overlap:]
            for line in new:
                buf.append(line.rstrip("\n\r"))
            return new

# ── process controller ─────────────────────────────────────────────────────────
class ServerController:
    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._ring = RingBuffer()
        self._start_time: float = 0.0
        self._ready = False
        self._lock_ready = threading.Lock()
        self._ready_timeout: float = 0.0  # time at which ready check expires
        self._ready_timeout_lock = threading.Lock()

    # -- helpers --
    def _is_ready(self) -> bool:
        with self._lock_ready:
            return self._ready

    def _set_ready(self, v: bool):
        with self._lock_ready:
            self._ready = v
        if v:
            with self._ready_timeout_lock:
                self._ready_timeout = 0.0  # clear timeout once ready

    def _watchdog_thread(self, proc: subprocess.Popen, timeout: float):
        """If the process doesn't become ready within timeout, log a warning."""
        time.sleep(timeout)
        with self._ready_timeout_lock:
            expired = self._ready_timeout > 0
        if expired and not self._is_ready():
            with self._lock:
                dead = proc.poll() is not None
            if dead:
                self._log(f"llama-server (PID {proc.pid}) exited before becoming ready")
            else:
                self._log(f"llama-server (PID {proc.pid}) did not become ready within {timeout}s — may still be downloading")

    # -- thread that reads child stdout/stderr --
    def _reader_thread(self, proc: subprocess.Popen):
        """Continuously drain stdout/stderr into the ring buffer and watch for ready."""
        # When stderr=STDOUT, proc.stderr is None — just read from stdout
        streams = [proc.stdout]
        if proc.stderr is not None:
            streams.append(proc.stderr)
        for stream in streams:
            for line in iter(stream.readline, ""):
                self._ring.push(f"[server] {line}")
                if "server is listening" in line:
                    self._set_ready(True)
                    return  # ready — no need to keep reading
        # stream closed without seeing "server is listening"
        # process may have crashed; the poll() check in status() will catch it

    def _log(self, msg: str):
        """Push a manager-side log line into the ring buffer."""
        self._ring.push(f"[manager] {msg}")

    # -- public API --
    def start(self, model: str, host: str, port: int, ctx_size: int,
              n_gpu_layers: int, extra: str) -> dict:
        """Spawn llama-server. Returns status dict."""
        self.stop()  # kill anything running first
        self._set_ready(False)
        self._start_time = time.time()

        # build command
        cmd = [LLAMA_SERVER]
        is_local = os.path.isfile(model)
        if is_local:
            cmd += ["-m", model]
            self._log(f"Starting llama-server (local model) → {model}")
        else:
            cmd += ["-hf", model]
            self._log(f"Starting llama-server (HF download) → {model}")
            self._log("(watch the [server] logs below for download progress)")
        cmd += ["--host", host, "--port", str(port),
                "--ctx-size", str(ctx_size),
                "--n-gpu-layers", str(n_gpu_layers)]
        if extra:
            cmd += extra.split()

        self._log(f"Command: {' '.join(cmd)}")

        # spawn
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError:
            err = f"llama-server binary not found: {LLAMA_SERVER}"
            self._log(err)
            return {"ok": False, "error": err}
        except Exception as e:
            self._log(f"Failed to spawn: {e}")
            return {"ok": False, "error": str(e)}

        self._proc = proc
        self._log(f"llama-server PID {proc.pid} started")

        # watchdog: if not ready after 120 s, mark as timed out
        ready_timeout = 120.0
        with self._ready_timeout_lock:
            self._ready_timeout = time.time() + ready_timeout
        t_watch = threading.Thread(
            target=self._watchdog_thread, args=(proc, ready_timeout), daemon=True
        )
        t_watch.start()

        t = threading.Thread(target=self._reader_thread, args=(proc,), daemon=True)
        t.start()
        return {"ok": True}

    def stop(self):
        with self._lock:
            if self._proc and self._proc.poll() is None:
                pid = self._proc.pid
                self._log(f"Stopping llama-server (PID {pid})…")
                try:
                    self._proc.send_signal(signal.SIGTERM)
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._log(f"PID {pid} did not exit in 5 s — killing")
                    self._proc.kill()
                    self._proc.wait()
                except Exception as e:
                    self._log(f"Stop error: {e}")
                    pass
                self._proc = None
        self._set_ready(False)

    def status(self) -> dict:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return {"running": False, "ready": False, "pid": None, "uptime": 0}
        uptime = time.time() - self._start_time
        return {
            "running": True,
            "ready": self._is_ready(),
            "pid": proc.pid,
            "uptime": round(uptime, 1),
        }

    def logs(self) -> list[str]:
        return self._ring.snapshot()

    def logs_new(self, lines: list[str]) -> list[str]:
        return self._ring.append_new(lines)

    def config(self) -> dict:
        """Return last-used config (or defaults)."""
        return getattr(self, "_last_config", {})

    def set_config(self, cfg: dict):
        self._last_config = cfg

# ── model discovery ────────────────────────────────────────────────────────────
def discover_models() -> list[dict]:
    models: list[dict] = []
    seen = set()

    for base in MODEL_DIRS:
        base = os.path.expanduser(base)
        if not os.path.isdir(base):
            continue
        for root, _dirs, files in os.walk(base):
            for f in files:
                if not f.endswith(".gguf"):
                    continue
                if "ggml-vocab" in f or f.startswith("mmproj"):
                    continue
                full = os.path.join(root, f)
                sz = os.path.getsize(full) if os.path.isfile(full) else 0
                if sz < MIN_MODEL_SIZE:
                    continue
                rel = os.path.relpath(full, base)
                key = os.path.abspath(full)
                if key in seen:
                    continue
                seen.add(key)
                models.append({
                    "name": f,
                    "path": full,
                    "size_M": round(sz / 1024 / 1024, 1),
                    "dir": os.path.relpath(root, base),
                })
    models.sort(key=lambda m: m["name"].lower())
    return models

# ── HTTP handler ───────────────────────────────────────────────────────────────
controller = ServerController()

class Handler(BaseHTTPRequestHandler):
    # suppress default stderr logging
    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length:
            return json.loads(self.rfile.read(length))
        return {}

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/")

        # serve index.html
        if path in ("", "/"):
            self._serve_file(os.path.join(HERE, "index.html"), "text/html; charset=utf-8")
            return

        if path == "/api/status":
            self._json(200, controller.status())
            return

        if path == "/api/models":
            self._json(200, {"models": discover_models()})
            return

        if path == "/api/logs/stream":
            self._sse_stream()
            return

        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")

        if path == "/api/start":
            body = self._read_body()
            cfg = {
                "model": body.get("model", ""),
                "host": body.get("host", "127.0.0.1"),
                "port": int(body.get("port", 8080)),
                "ctx_size": int(body.get("ctx_size", 4096)),
                "n_gpu_layers": int(body.get("n_gpu_layers", -1)),
                "extra": body.get("extra", ""),
            }
            controller.set_config(cfg)
            result = controller.start(**cfg)
            if result.get("ok"):
                self._json(200, {"ok": True})
            else:
                self._json(500, {"ok": False, "error": result.get("error", "unknown")})
            return

        if path == "/api/stop":
            controller.stop()
            self._json(200, {"ok": True})
            return

        self._json(404, {"error": "not found"})

    # ── SSE stream ───────────────────────────────────────────────────────────
    def _sse_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        f = self.wfile

        # send initial snapshot
        for line in controller.logs():
            f.write(f"data: {json.dumps(line)}\n\n".encode())

        f.flush()

        # periodically send new lines
        last = controller.logs()
        while True:
            time.sleep(1)
            try:
                new = controller.logs_new(last)
                for line in new:
                    f.write(f"data: {json.dumps(line)}\n\n".encode())
                f.flush()
                last = controller.logs()
                # check if process died
                with controller._lock:
                    if controller._proc is None or controller._proc.poll() is not None:
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                break

    # ── static file helper ───────────────────────────────────────────────────
    def _serve_file(self, path: str, mime: str):
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except FileNotFoundError:
            self._json(404, {"error": "not found"})

# ── main ───────────────────────────────────────────────────────────────────────
def main():
    server = HTTPServer((HOST, PORT), Handler)
    print(f"llama-server manager → http://{HOST}:{PORT}", flush=True)

    # open browser
    threading.Timer(0.5, webbrowser.open, args=[f"http://{HOST}:{PORT}"]).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        controller.stop()
        server.shutdown()

if __name__ == "__main__":
    main()
