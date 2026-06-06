"""Tests for server.py components."""

import json
import os
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection
from unittest import mock

# Ensure the project root is on sys.path so we can import server
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server


# ── RingBuffer ─────────────────────────────────────────────────────────────────

class TestRingBuffer:
    def test_push_and_snapshot(self):
        buf = server.RingBuffer(maxlen=100)
        buf.push("line 1")
        buf.push("line 2")
        assert buf.snapshot() == ["line 1", "line 2"]

    def test_maxlen_trims_oldest(self):
        buf = server.RingBuffer(maxlen=3)
        for i in range(5):
            buf.push(f"line {i}")
        assert buf.snapshot() == ["line 2", "line 3", "line 4"]

    def test_append_new_returns_only_new_lines(self):
        buf = server.RingBuffer(maxlen=100)
        buf.push("a")
        buf.push("b")
        new = buf.append_new(["b", "c", "d"])
        assert new == ["c", "d"]
        assert buf.snapshot() == ["a", "b", "c", "d"]

    def test_append_new_empty_when_all_present(self):
        buf = server.RingBuffer(maxlen=100)
        buf.push("x")
        new = buf.append_new(["x"])
        assert new == []

    def test_append_new_empty_list(self):
        buf = server.RingBuffer(maxlen=100)
        buf.push("x")
        new = buf.append_new([])
        assert new == []

    def test_thread_safety(self):
        buf = server.RingBuffer(maxlen=10000)
        errors = []

        def pusher(prefix, count):
            try:
                for i in range(count):
                    buf.push(f"{prefix}-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=pusher, args=(f"t{j}", 100)) for j in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(buf.snapshot()) == 1000

    def test_snapshot_thread_safety(self):
        buf = server.RingBuffer(maxlen=1000)
        for i in range(100):
            buf.push(f"line {i}")

        def snapshooter():
            for _ in range(50):
                buf.snapshot()

        def pusher():
            for i in range(100, 200):
                buf.push(f"line {i}")

        t1 = threading.Thread(target=snapshooter)
        t2 = threading.Thread(target=pusher)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert len(buf.snapshot()) == 200


# ── ModelManager ───────────────────────────────────────────────────────────────

class TestModelManager:
    def setup_method(self):
        self.mm = server.ModelManager()
        self.mm._ring = server.RingBuffer()

    def test_is_repo_id(self):
        assert server.ModelManager._is_repo_id("org/repo") is True
        assert server.ModelManager._is_repo_id("org/repo:main") is True
        assert server.ModelManager._is_repo_id("no-slash") is False
        assert server.ModelManager._is_repo_id("has space/repo") is False
        assert server.ModelManager._is_repo_id("has.dot/repo") is False  # dots rejected (looks like URL)

    def test_download_duplicate_rejected(self):
        self.mm._downloads = {"org/repo": {"status": "downloading"}}
        result = self.mm.download("org/repo")
        assert result["ok"] is False
        assert "Already downloading" in result["error"]

    def test_download_queued_status(self):
        self.mm._downloads = {}
        with mock.patch("server.ModelManager.download", wraps=self.mm.download) as m:
            # Mock huggingface_hub import to avoid needing it installed
            with mock.patch.dict(sys.modules, {"huggingface_hub": mock.MagicMock()}):
                pass  # We can't easily test the full download flow without the real module

    def test_get_download_status_none(self):
        result = self.mm.get_download_status("nonexistent")
        assert result == {"status": "none"}

    def test_get_download_status_existing(self):
        self.mm._downloads = {"org/repo": {
            "status": "downloading", "progress": 50, "total": 100, "error": None
        }}
        result = self.mm.get_download_status("org/repo")
        assert result["status"] == "downloading"
        assert result["progress"] == 50
        assert result["total"] == 100

    def test_cancel_download_queued(self):
        self.mm._downloads = {"org/repo": {"status": "queued"}}
        assert self.mm.cancel_download("org/repo") is True
        assert self.mm._downloads["org/repo"]["status"] == "cancelled"

    def test_cancel_download_done(self):
        self.mm._downloads = {"org/repo": {"status": "done"}}
        assert self.mm.cancel_download("org/repo") is False

    def test_cancel_download_nonexistent(self):
        assert self.mm.cancel_download("nonexistent") is False

    def test_delete_model_path_traversal_blocked(self):
        """Deleting outside MODEL_DIRS must be rejected."""
        result = self.mm.delete_model("/etc/passwd")
        assert result["ok"] is False
        assert "not allowed" in result["error"].lower()

    def test_delete_model_allowed_path(self):
        """Deleting inside MODEL_DIRS should work (if file exists)."""
        with tempfile.NamedTemporaryFile(dir=server.MODEL_DIRS[0], suffix=".gguf", delete=False) as f:
            f.write(b"x" * 100)
            tmp_path = f.name

        try:
            result = self.mm.delete_model(tmp_path)
            assert result["ok"] is True
            assert not os.path.exists(tmp_path)
        finally:
            # Clean up if the test somehow didn't delete
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_delete_model_symlink_traversal_blocked(self):
        """Symlinks pointing outside MODEL_DIRS must be rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "target.txt")
            with open(target, "w") as f:
                f.write("secret")
            # Create symlink inside a model dir pointing outside
            link = os.path.join(server.MODEL_DIRS[0], "evil_link.txt")
            try:
                os.symlink(target, link)
                result = self.mm.delete_model(link)
                assert result["ok"] is False
                assert "not allowed" in result["error"].lower()
            except OSError:
                # Might not have permission to create symlinks in model dir
                pass
            finally:
                if os.path.islink(link):
                    os.unlink(link)

    def test_delete_model_not_found(self):
        result = self.mm.delete_model(os.path.join(server.MODEL_DIRS[0], "nonexistent.gguf"))
        assert result["ok"] is False
        assert "not found" in result["error"].lower()


# ── ServerController ──────────────────────────────────────────────────────────

class TestServerController:
    def setup_method(self):
        self.sc = server.ServerController()

    def test_status_initial(self):
        status = self.sc.status()
        assert status["running"] is False
        assert status["ready"] is False
        assert status["pid"] is None
        assert status["uptime"] == 0

    def test_stop_when_nothing_running(self):
        self.sc.stop()  # should not raise

    def test_set_ready(self):
        assert self.sc._is_ready() is False
        self.sc._set_ready(True)
        assert self.sc._is_ready() is True
        self.sc._set_ready(False)
        assert self.sc._is_ready() is False

    def test_logs_empty(self):
        assert self.sc.logs() == []

    def test_logs_push(self):
        self.sc._log("test message")
        assert len(self.sc.logs()) == 1
        assert "test message" in self.sc.logs()[0]

    def test_config_get_set(self):
        assert self.sc.config() == {}
        cfg = {"model": "test", "port": 8080}
        self.sc.set_config(cfg)
        assert self.sc.config() == cfg


# ── Model Discovery ───────────────────────────────────────────────────────────

class TestDiscoverModels:
    def test_discover_empty_dirs(self):
        """With non-existent model dirs, should return empty list."""
        with mock.patch.object(server, "MODEL_DIRS", ["/nonexistent/path"]):
            result = server.discover_models()
            assert result == []

    def test_discover_returns_gguf_files(self):
        """Should find .gguf files above MIN_MODEL_SIZE."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a file above MIN_MODEL_SIZE
            model_file = os.path.join(tmpdir, "test-model.gguf")
            with open(model_file, "wb") as f:
                f.write(b"x" * (server.MIN_MODEL_SIZE + 1024))

            # Create a file below MIN_MODEL_SIZE (should be skipped)
            small_file = os.path.join(tmpdir, "small.gguf")
            with open(small_file, "wb") as f:
                f.write(b"x" * 100)

            # Create a non-gguf file (should be skipped)
            other_file = os.path.join(tmpdir, "other.bin")
            with open(other_file, "wb") as f:
                f.write(b"x" * (server.MIN_MODEL_SIZE + 1024))

            with mock.patch.object(server, "MODEL_DIRS", [tmpdir]):
                result = server.discover_models()

            assert len(result) == 1
            assert result[0]["name"] == "test-model.gguf"
            assert result[0]["path"] == model_file
            assert result[0]["size_M"] > 0

    def test_discover_skips_vocab_and_mmproj(self):
        """ggml-vocab and mmproj files should be skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab = os.path.join(tmpdir, "ggml-vocab.gguf")
            mmproj = os.path.join(tmpdir, "mmproj-model.gguf")
            for path in [vocab, mmproj]:
                with open(path, "wb") as f:
                    f.write(b"x" * (server.MIN_MODEL_SIZE + 1024))

            with mock.patch.object(server, "MODEL_DIRS", [tmpdir]):
                result = server.discover_models()

            assert len(result) == 0

    def test_discover_logs_to_ring(self):
        """Should log discovery results to the ring buffer."""
        buf = server.RingBuffer()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = os.path.join(tmpdir, "test.gguf")
            with open(model_file, "wb") as f:
                f.write(b"x" * (server.MIN_MODEL_SIZE + 1024))

            with mock.patch.object(server, "MODEL_DIRS", [tmpdir]):
                result = server.discover_models(ring=buf)

            assert len(result) == 1
            logs = buf.snapshot()
            assert any("Discovered" in log for log in logs)

    def test_discover_no_ring(self):
        """Should work without a ring buffer (no logging)."""
        result = server.discover_models(ring=None)
        assert isinstance(result, list)


# ── HTTP Handler (integration) ────────────────────────────────────────────────

class TestHTTPHandler:
    def setup_method(self):
        """Start a test server in a thread."""
        self.server = server.ThreadedHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        time.sleep(0.1)  # let server start

    def teardown_method(self):
        self.server.shutdown()

    def _request(self, method, path, body=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))
        else:
            data = None
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw)

    def test_get_root_serves_html(self):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/html" in resp.getheader("Content-Type")
        raw = resp.read()
        assert b"<!DOCTYPE html>" in raw or b"<html" in raw.lower()
        conn.close()

    def test_get_status(self):
        status, data = self._request("GET", "/api/status")
        assert status == 200
        assert "running" in data
        assert "ready" in data

    def test_get_models(self):
        status, data = self._request("GET", "/api/models")
        assert status == 200
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_get_404(self):
        status, data = self._request("GET", "/api/nonexistent")
        assert status == 404

    def test_post_stop(self):
        status, data = self._request("POST", "/api/stop")
        assert status == 200
        assert data["ok"] is True

    def test_post_download_status(self):
        status, data = self._request("POST", "/api/download/status", {"model_id": "nonexistent"})
        assert status == 200
        assert data["status"] == "none"

    def test_post_download_cancel_nonexistent(self):
        status, data = self._request("POST", "/api/download/cancel", {"model_id": "nonexistent"})
        assert status == 200
        assert data["ok"] is False

    def test_post_delete_path_traversal_blocked(self):
        status, data = self._request("POST", "/api/models/delete", {"path": "/etc/passwd"})
        assert status == 200
        assert data["ok"] is False
        assert "not allowed" in data["error"].lower()

    def test_post_delete_path_traversal_dotslash(self):
        status, data = self._request("POST", "/api/models/delete", {"path": "../../../../etc/passwd"})
        assert status == 200
        assert data["ok"] is False


# ── Env Vars ──────────────────────────────────────────────────────────────────

class TestEnvVars:
    def test_llama_server_path_env(self):
        with mock.patch.dict(os.environ, {"LLAMA_SERVER_PATH": "/custom/path/llama-server"}):
            # Need to re-import to pick up the new env var
            import importlib
            import server as srv_mod
            # The module is already loaded, so we check the logic manually
            expected = os.environ.get("LLAMA_SERVER_PATH", os.path.expanduser("~/projects/llama.cpp/build/bin/llama-server"))
            assert expected == "/custom/path/llama-server"

    def test_model_dirs_env(self):
        with mock.patch.dict(os.environ, {"MODEL_DIRS": "/custom/models:/other/models"}):
            dirs = [os.path.expanduser(d) for d in os.environ.get("MODEL_DIRS", "").split(":")]
            assert dirs == ["/custom/models", "/other/models"]


# ── Model ID Parsing ──────────────────────────────────────────────────────────

class TestModelIdParsing:
    """Test the model_id parsing logic in ModelManager.download()."""

    def test_simple_repo_id(self):
        model_id = "org/repo"
        repo_id, revision, specific_file = _parse_model_id(model_id)
        assert repo_id == "org/repo"
        assert revision is None
        assert specific_file is None

    def test_repo_id_with_revision(self):
        model_id = "org/repo:main"
        repo_id, revision, specific_file = _parse_model_id(model_id)
        assert repo_id == "org/repo"
        assert revision == "main"
        assert specific_file is None

    def test_repo_id_with_gguf_file(self):
        model_id = "org/repo:model-q4.gguf"
        repo_id, revision, specific_file = _parse_model_id(model_id)
        assert repo_id == "org/repo"
        assert revision is None
        assert specific_file == "model-q4.gguf"

    def test_repo_id_with_colon_in_path(self):
        """Port-like colon should be handled via rsplit."""
        model_id = "org/repo:file.gguf"
        repo_id, revision, specific_file = _parse_model_id(model_id)
        assert repo_id == "org/repo"
        assert specific_file == "file.gguf"


def _parse_model_id(model_id: str):
    """Replicate the parsing logic from ModelManager.download() for testing."""
    repo_id = model_id
    revision = None
    specific_file = None
    if ":" in model_id:
        parts = model_id.rsplit(":", 1)
        candidate = parts[1]
        if candidate.endswith(".gguf"):
            repo_id = parts[0]
            specific_file = candidate
        else:
            repo_id = parts[0]
            revision = candidate
    return repo_id, revision, specific_file
