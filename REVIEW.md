# Code Review: llama-server-manager

Date: 2026-06-06

---

## Overall Impression

Clean, focused project with a nice dark GitHub-style UI. The zero-dependency philosophy (stdlib Python + vanilla HTML/JS) is well-executed. However, there's a **critical syntax bug** and several other issues to address.

---

## 🔴 Critical Bug

### 1. Duplicate `except` block in `ModelManager.download()` (server.py ~line 210)

```python
            except Exception as e:
                self._downloads[repo_id]["status"] = "error"
                self._downloads[repo_id]["error"] = str(e)
                self._log(f"❌ Download failed for {repo_id}: {e}")

                self._downloads[repo_id]["status"] = "done"                  # ← dead code after except
                self._downloads[repo_id]["progress"] = total_size
                self._downloads[repo_id]["local_path"] = dest_dir
                self._log(f"✅ Downloaded {repo_id} → {dest_dir}")            # ← these 4 lines are inside the except block!
            except Exception as e:                                           # ← second except with no try — SyntaxError
                self._downloads[repo_id]["status"] = "error"
                self._downloads[repo_id]["error"] = str(e)
                self._log(f"❌ Download failed for {repo_id}: {e}")
```

Two problems:
- The "✅ Downloaded" lines are indented inside the first `except` block — they'll execute on **error**, not success
- A second bare `except` follows with no new `try` — this is a **`SyntaxError`** that would crash on any download attempt

---

## 🟡 Security Issues

### 2. Arbitrary file deletion via path traversal

`/api/models/delete` accepts a raw `path` from the client with no validation:

```python
def delete_model(self, path: str) -> dict:
    if not os.path.isfile(path):
        return {"ok": False, ...}
    os.remove(path)  # any path on disk
```

A malicious client could send `{"path": "/etc/passwd"}`. At minimum, validate that the resolved path is inside one of `MODEL_DIRS`.

### 3. No authentication

All endpoints (start/stop/delete/download) are unprotected. On `127.0.0.1` this is fine for local use, but worth noting if you ever expose it.

### 4. CORS wildcard on SSE

`Access-Control-Allow-Origin: *` on the logs stream — probably fine locally but worth tightening if needed.

---

## 🟡 Logic / Functional Issues

### 5. `_reader_thread` stops reading after "server is listening"

```python
if "server is listening" in line:
    self._set_ready(True)
    return  # ← stops reading all subsequent logs!
```

All server output **after startup** (client connections, errors, etc.) is silently dropped. Remove the `return` and let it keep reading.

### 6. Download progress never updates

The progress bar polls `/api/download/status`, but `huggingface_hub.snapshot_download()` is called without a progress callback, so `progress` stays at `0` until the download completes. The UI shows `0% · … MB` the entire time. Use `huggingface_hub.utils.tqdm` or a custom callback to track actual bytes downloaded.

### 7. SSE stream never reconnects after process death

When the server process dies, the SSE loop breaks (`break`), closing the connection permanently. The browser's `EventSource` auto-reconnect logic fires, but the log line count on the UI keeps incrementing from stale state. Consider resetting `logLineCount` or handling reconnection more gracefully.

---

## 🟢 Code Quality Observations

**Good:**
- `RingBuffer` with thread-safe locking is clean
- XSS protection via `esc()` in the JS (DOM-based escaping, not innerHTML with raw strings)
- Threading model is sound (`ThreadingMixIn`, daemon threads for downloads/reader)
- SIGTERM → SIGKILL escalation with 5s timeout for graceful shutdown
- localStorage persistence for launch config
- Nice status pill with stopped/loading/running states

**Could improve:**
- **Hardcoded paths** — `LLAMA_SERVER` and `MODEL_DIRS` are absolute. Consider env vars (`LLAMA_SERVER_PATH`, `MODEL_DIRS`) or a config file so it's portable.
- **`discover_models()` calls `controller._log()`** — tight coupling between the standalone function and the global singleton. Pass the ring buffer as a parameter instead.
- **No linting/formatting** — consider adding a `[tool.ruff]` section to `pyproject.toml` or at least running `ruff check` / `flake8`.

---

## 📋 Action Items (priority order)

| # | Issue | Severity | Effort | File(s) |
|---|-------|----------|--------|---------|
| 1 | Fix duplicate `except` + dead code in `download()` | 🔴 Critical | Small | server.py |
| 2 | Validate delete paths against `MODEL_DIRS` | 🟡 Security | Small | server.py |
| 3 | Remove `return` in `_reader_thread` after ready | 🟡 Functional | Trivial | server.py |
| 4 | Add download progress callback | 🟡 UX | Medium | server.py, index.html |
| 5 | Externalize hardcoded paths via env vars | 🟢 Portability | Small | server.py |
| 6 | Expand `.gitignore` | 🟢 Hygiene | Trivial | .gitignore |
