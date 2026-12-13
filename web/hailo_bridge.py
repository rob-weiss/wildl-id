"""Restricted local bridge from container clients to the host Hailo server."""

import argparse
import http.client
import json
import os
import signal
import socket
import socketserver
import stat
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

MAX_BODY = 16384
MAX_STREAM_BODY = 131072
MAX_MESSAGES = 12
MODEL = "qwen2.5-coder:1.5b"


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=95)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def chat(path, messages):
    connection = UnixConnection(path)
    try:
        body = json.dumps({"messages": messages})
        connection.request("POST", "/chat", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read(MAX_BODY + 1))
        if response.status != 200:
            raise RuntimeError(payload.get("error", "Model request failed"))
        content = payload["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Invalid response")
        return content
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Model service unavailable or returned an invalid response") from error
    finally:
        connection.close()


def stream_chat(path, messages):
    connection = UnixConnection(path)
    try:
        body = json.dumps({"messages": messages, "stream": True})
        connection.request("POST", "/chat", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            payload = json.loads(response.read(MAX_BODY + 1))
            raise RuntimeError(payload.get("error", "Model request failed"))
        total = 0
        while True:
            line = response.readline(MAX_BODY + 1)
            total += len(line)
            if not line or len(line) > MAX_BODY or total > MAX_STREAM_BODY:
                raise ValueError("Incomplete or oversized model response")
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("Invalid response")
            if "error" in payload:
                raise RuntimeError(payload["error"])
            content = payload["message"]["content"]
            done = payload["done"]
            if not isinstance(content, str) or not isinstance(done, bool):
                raise ValueError("Invalid response")
            if content:
                yield content
            if done:
                return
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Model service unavailable or returned an invalid response") from error
    finally:
        connection.close()


class BridgeHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.request.settimeout(self.server.request_timeout)

    def log_message(self, _format, *_args):
        pass

    def respond(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                raise ValueError("Invalid request size")
            body = self.rfile.read(length)
            if self.path != "/chat":
                self.respond(404, {"error": "Unsupported operation"})
                return
            request = json.loads(body)
            if not isinstance(request, dict) or set(request) not in ({"messages"}, {"messages", "stream"}):
                raise ValueError("Invalid request")
            streaming = request.get("stream", False)
            if not isinstance(streaming, bool):
                raise ValueError("Invalid streaming flag")
            messages = request["messages"]
            if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
                raise ValueError("Invalid messages")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or set(message) != {"role", "content"}
                    or not isinstance(message["role"], str)
                    or message["role"] not in {"system", "user", "assistant"}
                    or not isinstance(message["content"], str)
                    or not message["content"]
                ):
                    raise ValueError("Invalid message")
        except (ValueError, json.JSONDecodeError):
            self.respond(400, {"error": "Invalid request"})
            return

        if not self.server.gate.acquire(blocking=False):
            self.respond(429, {"error": "Model is busy"})
            return
        try:
            payload = json.dumps({
                "model": MODEL,
                "messages": messages,
                "stream": streaming,
                "options": {"temperature": 0, "num_predict": 128},
            })
            connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=90)
            try:
                connection.request("POST", "/api/chat", payload, {"Content-Type": "application/json"})
                upstream = connection.getresponse()
                if streaming:
                    self.relay_stream(upstream)
                    return
                data = upstream.read(MAX_BODY + 1)
                if upstream.status != 200 or len(data) > MAX_BODY:
                    self.respond(502, {"error": "Model request failed"})
                    return
                result = json.loads(data)
                content = result["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("Invalid model response")
                self.respond(200, {"message": {"content": content}})
            finally:
                connection.close()
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            self.respond(502, {"error": "Model unavailable or returned an invalid response"})
        finally:
            self.server.gate.release()

    def relay_stream(self, upstream):
        if upstream.status != 200:
            self.respond(502, {"error": "Model request failed"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        total = 0
        try:
            while True:
                line = upstream.readline(MAX_BODY + 1)
                total += len(line)
                if not line or total > MAX_STREAM_BODY or len(line) > MAX_BODY:
                    raise ValueError("Incomplete or oversized model response")
                result = json.loads(line)
                if not isinstance(result, dict):
                    raise ValueError("Invalid model response")
                if result.get("error"):
                    raise ValueError("Model returned an error")
                content = result["message"]["content"]
                done = result.get("done")
                if not isinstance(content, str) or not isinstance(done, bool):
                    raise ValueError("Invalid model response")
                data = {"done": done, "message": {"content": content}}
                self.wfile.write(json.dumps(data).encode() + b"\n")
                self.wfile.flush()
                if done:
                    return
        except (ValueError, KeyError, TypeError, http.client.HTTPException, OSError):
            try:
                self.wfile.write(b'{"error":"Model unavailable or returned an invalid response"}\n')
                self.wfile.flush()
            except OSError:
                pass


class BridgeServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, port=8000):
        self.path = Path(path)
        self.port = port
        self.request_timeout = 5
        self.gate = threading.BoundedSemaphore(1)
        super().__init__(path, BridgeHandler, bind_and_activate=False)
        self.server_bind()
        os.chmod(path, 0o600)
        self.server_activate()

    def server_close(self):
        super().server_close()
        self.path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(args.socket)
    if path.exists():
        existing = path.lstat()
        if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.getuid():
            raise RuntimeError("Socket path exists and is not an owned socket")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1)
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError("Bridge socket is already in use")

    def stop(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with BridgeServer(args.socket) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
