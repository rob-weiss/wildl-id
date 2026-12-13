import http.client
import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from web.hailo_bridge import BridgeServer, chat
from web import hailo_bridge


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=5)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.path)


class FakeModel(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        time.sleep(self.server.response_delay)
        if self.server.requests[-1].get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            try:
                self.wfile.write(b'{"message":{"content":"first"},"done":false}\n')
                self.wfile.flush()
                self.server.stream_started.set()
                if not self.server.stream_continue.wait(5):
                    return
                if self.server.truncate_stream:
                    return
                self.wfile.write(b'{"message":{"content":" second"},"done":false}\n')
                self.wfile.write(b'{"message":{"content":"!"},"done":true}\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        response = json.dumps(self.server.response_body).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_args):
        pass


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        self.model.requests = []
        self.model.response_delay = 0
        self.model.response_body = {"message": {"content": "answer"}, "done": True}
        self.model.stream_started = threading.Event()
        self.model.stream_continue = threading.Event()
        self.model.truncate_stream = False
        self.addCleanup(self.model.stream_continue.set)
        threading.Thread(target=self.model.serve_forever, daemon=True).start()
        self.addCleanup(self.model.server_close)
        self.addCleanup(self.model.shutdown)
        self.path = Path(self.temp.name) / "model.sock"
        self.bridge = BridgeServer(str(self.path), self.model.server_address[1])
        threading.Thread(target=self.bridge.serve_forever, daemon=True).start()
        self.addCleanup(self.bridge.server_close)
        self.addCleanup(self.bridge.shutdown)

    def request(self, payload, path="/chat"):
        conn = UnixConnection(self.path)
        body = json.dumps(payload).encode()
        conn.request("POST", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        content = response.read()
        conn.close()
        return response.status, json.loads(content)

    def test_chat_forwards_only_to_configured_model(self):
        status, response = self.request({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(status, 200)
        self.assertEqual(response["message"]["content"], "answer")
        self.assertEqual(self.model.requests[0]["model"], "qwen2.5-coder:1.5b")
        self.assertFalse(self.model.requests[0]["stream"])

    def test_rejects_unexpected_operations_without_reaching_model(self):
        status, _ = self.request({"model": "other", "messages": []})
        self.assertEqual(status, 400)
        status, _ = self.request({"messages": [{"role": "user", "content": "x"}]}, "/api/pull")
        self.assertEqual(status, 404)
        self.assertEqual(self.model.requests, [])

    def test_rejects_invalid_message_role_type(self):
        status, response = self.request({"messages": [{"role": [], "content": "hello"}]})
        self.assertEqual(status, 400)
        self.assertIn("Invalid", response["error"])
        self.assertEqual(self.model.requests, [])

    def test_socket_is_private_to_the_user(self):
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_busy_bridge_rejects_another_request(self):
        self.bridge.gate.acquire()
        try:
            status, result = self.request({"messages": [{"role": "user", "content": "hello"}]})
        finally:
            self.bridge.gate.release()
        self.assertEqual(status, 429)
        self.assertIn("busy", result["error"])
        self.assertEqual(self.model.requests, [])

    def test_oversized_request_is_rejected(self):
        status, _ = self.request({"messages": [{"role": "user", "content": "x" * 17000}]})
        self.assertEqual(status, 400)
        self.assertEqual(self.model.requests, [])

    def test_chat_client_returns_model_content(self):
        response = chat(str(self.path), [{"role": "user", "content": "hello"}])
        self.assertEqual(response, "answer")

    def test_stream_delivers_chunks_before_completion_and_remains_busy(self):
        iterator = hailo_bridge.stream_chat(str(self.path), [{"role": "user", "content": "hello"}])
        self.addCleanup(iterator.close)
        self.assertEqual(next(iterator), "first")
        self.assertTrue(self.model.stream_started.wait(2))
        self.assertTrue(self.model.requests[0]["stream"])
        status, response = self.request({"messages": [{"role": "user", "content": "another"}]})
        self.assertEqual(status, 429)
        self.assertIn("busy", response["error"].lower())
        self.model.stream_continue.set()
        self.assertEqual(list(iterator), [" second", "!"])

    def test_stream_reports_upstream_failure(self):
        self.bridge.port = 0
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            list(hailo_bridge.stream_chat(str(self.path), [{"role": "user", "content": "hello"}]))

    def test_stream_reports_truncated_response_after_first_chunk(self):
        self.model.truncate_stream = True
        self.model.stream_continue.set()
        iterator = hailo_bridge.stream_chat(str(self.path), [{"role": "user", "content": "hello"}])
        self.assertEqual(next(iterator), "first")
        with self.assertRaisesRegex(RuntimeError, "invalid response"):
            next(iterator)

    def test_chat_client_reports_busy(self):
        self.bridge.gate.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                chat(str(self.path), [{"role": "user", "content": "hello"}])
        finally:
            self.bridge.gate.release()

    def test_unavailable_model_returns_explicit_error(self):
        self.bridge.port = 0
        status, response = self.request({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(status, 502)
        self.assertIn("unavailable", response["error"].lower())

    def test_upstream_timeout_returns_explicit_error(self):
        self.model.response_delay = 0.3
        connection = http.client.HTTPConnection
        with patch("web.hailo_bridge.http.client.HTTPConnection",
                   side_effect=lambda host, port, timeout: connection(host, port, timeout=0.05)):
            status, response = self.request({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(status, 502)
        self.assertIn("unavailable", response["error"].lower())

    def test_invalid_model_response_returns_explicit_error(self):
        self.model.response_body = {"message": {"content": []}}
        status, response = self.request({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(status, 502)
        self.assertIn("invalid response", response["error"].lower())

    def test_request_content_is_not_logged(self):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            status, _ = self.request({"messages": [{"role": "user", "content": "private test text"}]})
        self.assertEqual(status, 200)
        self.assertNotIn("private test text", output.getvalue())

    def test_service_removes_socket_on_termination(self):
        path = Path(self.temp.name) / "service.sock"
        process = subprocess.Popen(
            [sys.executable, "-m", "web.hailo_bridge", "--socket", str(path)]
        )
        try:
            for _ in range(50):
                if path.exists():
                    break
                time.sleep(0.02)
            self.assertTrue(path.exists())
            process.terminate()
            process.wait(timeout=5)
            self.assertFalse(path.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_incomplete_request_does_not_hold_connection_indefinitely(self):
        self.bridge.request_timeout = 0.1
        client = socket.socket(socket.AF_UNIX)
        client.settimeout(2)
        self.addCleanup(client.close)
        client.connect(str(self.path))
        client.sendall(b"POST /chat HTTP/1.1\r\nHost: local\r\nContent-Length: 100\r\n\r\nx")
        self.assertEqual(client.recv(1024), b"")

    def test_service_recovers_stale_socket_but_not_a_live_socket(self):
        path = Path(self.temp.name) / "stale.sock"
        stale = socket.socket(socket.AF_UNIX)
        stale.bind(str(path))
        stale.close()
        process = subprocess.Popen([sys.executable, "-m", "web.hailo_bridge", "--socket", str(path)])
        try:
            for _ in range(100):
                probe = socket.socket(socket.AF_UNIX)
                try:
                    probe.connect(str(path))
                    break
                except ConnectionRefusedError:
                    if process.poll() is not None:
                        self.fail("service did not recover stale socket")
                    time.sleep(0.02)
                finally:
                    probe.close()
            else:
                self.fail("service did not start")
            other = subprocess.run(
                [sys.executable, "-m", "web.hailo_bridge", "--socket", str(path)],
                capture_output=True, timeout=5,
            )
            self.assertNotEqual(other.returncode, 0)
            self.assertIsNone(process.poll())
        finally:
            process.terminate()
            process.wait(timeout=5)
