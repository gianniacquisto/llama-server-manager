#!/usr/bin/env python3
"""llama-server manager — zero-dependency stdlib HTTP server + process controller."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs
from urllib.request import urlopen, Request
from urllib.error import URLError

# ── paths ──────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_SERVER = os.environ.get(
    "LLAMA_SERVER_PATH",
    os.path.expanduser("~/projects/llama.cpp/build/bin/llama-server"),
)
_MODEL_DIRS_DEFAULT = ":".join([
    os.path.expanduser("~/projects/llama.cpp/models"),
    os.path.expanduser("~/llms"),
    os.path.expanduser("~/.cache/huggingface"),
])
MODEL_DIRS = [
    os.path.expanduser(d) for d in os.environ.get("MODEL_DIRS", _MODEL_DIRS_DEFAULT).split(":")
]
RING_SIZE = 2000  # log lines kept in memory
MIN_MODEL_SIZE = 50 * 1024 * 1024  # 50 MB
HOST = "127.0.0.1"
PORT = 8770


# ── terminal logger ────────────────────────────────────────────────────────────
def term(msg: str):
    """Print a timestamped line to the terminal."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


# ── model manager ──────────────────────────────────────────────────────────────
class ModelManager:
    """Download and delete GGUF models."""

    def __init__(self):
        self._downloads: dict = {}  # model_id -> {status, progress, total, error}
        self._ring: RingBuffer | None = None

    def set_ring(self, ring: RingBuffer):
        self._ring = ring

    def _log(self, msg: str):
        if self._ring:
            self._ring.push(f"[model] {msg}")
        term(msg)

    # -- HF model search (lightweight, no extra deps) --
    @staticmethod
    def _is_repo_id(text: str) -> bool:
        """Check if text looks like a HuggingFace repo ID (org/repo)."""
        return "/" in text and " " not in text and "." not in text

    @staticmethod
    def search_hf(query: str, limit: int = 10) -> list[dict]:
        """Search Hugging Face models via the public API."""
        results = []

        # If input looks like a repo ID (org/repo), do exact lookup first
        if ModelManager._is_repo_id(query):
            repo_id = query.split(":")[0]  # strip any :revision suffix
            try:
                url = f"https://huggingface.co/api/models/{repo_id}"
                req = Request(url, headers={"User-Agent": "llama-server-manager"})
                with urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read())

                if data.get("id"):
                    files = data.get("files", []) or data.get("siblings", [])
                    gguf_files = [f.get("rfilename", "") for f in files if "gguf" in f.get("rfilename", "").lower()]
                    results.append({
                        "id": data.get("id", repo_id),
                        "name": data.get("id", repo_id),
                        "description": (data.get("tags", []) or [""])[0] if data.get("tags") else "",
                        "size": 0,
                        "downloads": data.get("downloads", 0),
                        "likes": data.get("likes", 0),
                        "gguf_files": gguf_files,
                    })
                    return results
            except Exception:
                pass  # fall through to search below

        # Otherwise do a fuzzy search
        try:
            url = f"https://huggingface.co/api/models?search={query}&limit={limit}&full=true"
            req = Request(url, headers={"User-Agent": "llama-server-manager"})
            with urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
            for m in data:
                id_ = m.get("id", "")
                # only gguf repos
                files = m.get("files", []) or m.get("siblings", [])
                if not any("gguf" in f.get("rfilename", "").lower() for f in files):
                    continue
                # collect available GGUF variants
                gguf_files = [f.get("rfilename", "") for f in files if "gguf" in f.get("rfilename", "").lower()]
                results.append({
                    "id": id_,
                    "name": m.get("id", ""),
                    "description": (m.get("tags", []) or [""])[0] if m.get("tags") else "",
                    "size": 0,  # size not available in search results
                    "downloads": m.get("downloads", 0),
                    "likes": m.get("likes", 0),
                    "gguf_files": gguf_files,
                })
        except Exception as e:
            results.append({"error": f"Search failed: {e}"})
        return results

    # -- download --
    def download(self, model_id: str) -> dict:
        """Start downloading a model from Hugging Face. Returns status."""
        # check if already downloading
        if model_id in self._downloads and self._downloads[model_id]["status"] in ("downloading", "queued"):
            return {"ok": False, "error": f"Already downloading {model_id}"}

        # check if huggingface_hub is available
        try:
            import huggingface_hub
        except ImportError:
            return {"ok": False, "error": "huggingface_hub not installed. Run: pip install huggingface_hub"}

        # parse repo_id, optional revision, and optional specific file
        # formats: "org/repo", "org/repo:revision", "org/repo:filename.gguf", "org/repo:filename-pattern"
        repo_id = model_id
        revision = None
        specific_file = None
        if ":" in model_id:
            parts = model_id.rsplit(":", 1)
            candidate = parts[1]
            # if it ends with .gguf, treat as filename not revision
            if candidate.endswith(".gguf"):
                repo_id = parts[0]
                specific_file = candidate
            else:
                repo_id = parts[0]
                # try as revision first; fall back to filename pattern if invalid
                revision = candidate

        self._downloads[repo_id] = {"status": "queued", "progress": 0, "total": 0, "error": None}
        extra_info = []
        if revision:
            extra_info.append(f"revision: {revision}")
        if specific_file:
            extra_info.append(f"file: {specific_file}")
        self._log(f"Queuing download: {repo_id}" + (f" ({', '.join(extra_info)})" if extra_info else ""))

        def _do_download():
            self._downloads[repo_id]["status"] = "downloading"
            self._log(f"Downloading {repo_id}…")
            try:
                hf = huggingface_hub.HfApi()

                # Try listing files with the revision; fall back to no revision if invalid
                use_revision = revision
                # If a non-revision pattern was provided, treat as filename filter
                filename_pattern = None
                files = None  # will be set below if revision or specific_file
                if revision and not specific_file:
                    try:
                        files = hf.list_repo_files(repo_id, revision=use_revision)
                    except Exception:
                        self._log(f"Revision '{revision}' not valid — treating as filename pattern")
                        use_revision = None
                        filename_pattern = revision
                        files = hf.list_repo_files(repo_id)
                elif revision:
                    files = hf.list_repo_files(repo_id, revision=use_revision)

                # list files if we haven't already
                if files is None:
                    files = hf.list_repo_files(repo_id)

                # find gguf files
                gguf_files = [f for f in files if f.endswith(".gguf")]
                if not gguf_files:
                    self._downloads[repo_id]["status"] = "error"
                    self._downloads[repo_id]["error"] = "No .gguf files found in repo"
                    self._log(f"No .gguf files found in {repo_id}")
                    return

                # download to the first model dir
                dest_dir = MODEL_DIRS[0]
                os.makedirs(dest_dir, exist_ok=True)

                def _get_file_size(fname):
                    try:
                        info = hf.model_info(repo_id, revision=use_revision)
                        if info and info.siblings:
                            for s in info.siblings:
                                if s.rfilename == fname:
                                    return s.size or 0
                    except Exception:
                        pass
                    return 0

                # determine what to download
                if specific_file:
                    allow_patterns = [specific_file]
                    self._log(f"Downloading only: {specific_file}")
                    total_size = 0
                    for fname in gguf_files:
                        if specific_file.lower() == fname.lower():
                            total_size += _get_file_size(fname)
                    self._downloads[repo_id]["total"] = total_size
                    self._log(f"Found {len([f for f in gguf_files if specific_file.lower() == f.lower()])} matching GGUF file(s), ~{total_size / 1e6:.0f} MB")
                elif filename_pattern:
                    allow_patterns = [f"*{filename_pattern}*"]
                    self._log(f"Downloading files matching '{filename_pattern}'")
                    total_size = 0
                    for fname in gguf_files:
                        if filename_pattern.lower() in fname.lower():
                            total_size += _get_file_size(fname)
                    self._downloads[repo_id]["total"] = total_size
                    self._log(f"Found {len([f for f in gguf_files if filename_pattern.lower() in f.lower()])} matching GGUF file(s), ~{total_size / 1e6:.0f} MB")
                else:
                    allow_patterns = ["*.gguf"]
                    total_size = 0
                    for fname in gguf_files:
                        total_size += _get_file_size(fname)
                    self._downloads[repo_id]["total"] = total_size
                    self._log(f"Found {len(gguf_files)} GGUF file(s), ~{total_size / 1e6:.0f} MB total")

                kwargs = {
                    "repo_id": repo_id,
                    "allow_patterns": allow_patterns,
                    "local_dir": dest_dir,
                    "resume_download": True,
                }
                if use_revision:
                    kwargs["revision"] = use_revision

                downloaded = huggingface_hub.snapshot_download(**kwargs)

                self._downloads[repo_id]["status"] = "done"
                self._downloads[repo_id]["progress"] = total_size if total_size else 0
                self._downloads[repo_id]["local_path"] = dest_dir
                self._log(f"✅ Downloaded {repo_id} → {dest_dir}")
            except Exception as e:
                self._downloads[repo_id]["status"] = "error"
                self._downloads[repo_id]["error"] = str(e)
                self._log(f"❌ Download failed for {repo_id}: {e}")

        threading.Thread(target=_do_download, daemon=True).start()
        return {"ok": True, "status": "queued", "model_id": repo_id}

    def get_download_status(self, model_id: str) -> dict:
        info = self._downloads.get(model_id)
        if not info:
            return {"status": "none"}
        return {"status": info["status"], "progress": info["progress"], "total": info["total"], "error": info["error"]}

    def cancel_download(self, model_id: str) -> bool:
        if model_id in self._downloads and self._downloads[model_id]["status"] in ("queued", "downloading"):
            self._downloads[model_id]["status"] = "cancelled"
            self._log(f"Cancelled download: {model_id}")
            return True
        return False

    # -- delete --
    def delete_model(self, path: str) -> dict:
        """Delete a model file. Returns result.

        Only allows deletion inside MODEL_DIRS to prevent path traversal.
        """
        resolved = os.path.realpath(path)
        allowed = any(resolved.startswith(os.path.realpath(d)) for d in MODEL_DIRS)
        if not allowed:
            return {"ok": False, "error": f"Path not allowed (must be inside a model dir): {path}"}
        if not os.path.isfile(resolved):
            return {"ok": False, "error": f"File not found: {path}"}
        try:
            size = os.path.getsize(resolved)
            name = os.path.basename(resolved)
            os.remove(resolved)
            self._log(f"🗑 Deleted {name} ({size / 1e6:.1f} MB freed)")
            return {"ok": True, "deleted": resolved, "freed_mb": round(size / 1024 / 1024, 1)}
        except Exception as e:
            self._log(f"❌ Delete failed for {resolved}: {e}")
            return {"ok": False, "error": str(e)}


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
def discover_models(ring: RingBuffer | None = None) -> list[dict]:
    """Scan MODEL_DIRS for .gguf files and return metadata.

    Args:
        ring: optional ring buffer to log discovery results into.
    """
    models: list[dict] = []
    seen = set()
    found_count = 0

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
                found_count += 1
                models.append({
                    "name": f,
                    "path": full,
                    "size_M": round(sz / 1024 / 1024, 1),
                    "dir": os.path.relpath(root, base),
                })
    if found_count and ring:
        ring.push(f"[manager] 📚 Discovered {found_count} model(s) in {len(MODEL_DIRS)} dirs")
    return models


# ── HTTP handler ───────────────────────────────────────────────────────────────
controller = ServerController()
model_manager = ModelManager()
model_manager.set_ring(controller._ring)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in a separate thread."""
    daemon_threads = True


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
            self._json(200, {"models": discover_models(controller._ring)})
            return

        if path == "/api/models/search":
            parsed = parse_qs(urlparse(self.path).query)
            search_query = parsed.get("q", [""])[0]
            limit = int(parsed.get("limit", [10])[0])
            results = model_manager.search_hf(search_query, limit)
            has_results = any("error" not in r for r in results)
            if has_results:
                exact_match = len(results) == 1 and ModelManager._is_repo_id(search_query)
                label = "exact lookup" if exact_match else f"search ({len(results)} results)"
                term(f"📦 {label}: {results[0]['id']}")
            else:
                term("⚠️  No GGUF models found — try a different search term")
            self._json(200, {"results": results})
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
            term(f"▶️  Starting server with model: {cfg['model']}")
            result = controller.start(**cfg)
            if result.get("ok"):
                self._json(200, {"ok": True})
            else:
                self._json(500, {"ok": False, "error": result.get("error", "unknown")})
            return

        if path == "/api/stop":
            term("⏹️  Stopping server")
            controller.stop()
            self._json(200, {"ok": True})
            return

        if path == "/api/models/delete":
            body = self._read_body()
            path_arg = body.get("path", "")
            term(f"🗑️  Delete request: {path_arg}")
            result = model_manager.delete_model(path_arg)
            self._json(200, result)
            return

        if path == "/api/download":
            body = self._read_body()
            model_id = body.get("model_id", "")
            term(f"⬇️  Download request: {model_id}")
            result = model_manager.download(model_id)
            self._json(200, result)
            return

        if path == "/api/download/status":
            body = self._read_body()
            model_id = body.get("model_id", "")
            self._json(200, model_manager.get_download_status(model_id))
            return

        if path == "/api/download/cancel":
            body = self._read_body()
            model_id = body.get("model_id", "")
            term(f"⛔ Cancel download: {model_id}")
            self._json(200, {"ok": model_manager.cancel_download(model_id)})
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
    term("Starting llama-server manager…")
    server = ThreadedHTTPServer((HOST, PORT), Handler)
    term(f"Web UI available at http://{HOST}:{PORT}")

    # open browser
    threading.Timer(0.5, webbrowser.open, args=[f"http://{HOST}:{PORT}"]).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        term("\nShutting down…")
        controller.stop()
        server.shutdown()

if __name__ == "__main__":
    main()
