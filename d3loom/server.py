"""Local, serialized System One inference on a single AMD GPU."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .gpu import TARGET
from .protocol import MODEL, Service

MAX_BODY = 12 * 1024 * 1024


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def invalid_constant(_):
    raise ValueError("non-finite number")


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def send_json(self, status, data):
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != "/health":
            return self.send_json(404, {"error": "unknown path"})
        gpu = self.server.service.model.gpu
        self.send_json(
            200,
            {
                "status": "ok",
                "model": MODEL,
                "device": gpu.name,
                "target": TARGET,
                "loom_kernels": len(gpu.kernels),
                "launches": gpu.calls,
                "device_bytes": gpu.allocated,
            },
        )

    def do_POST(self):
        if self.path != "/v1/systemone":
            return self.send_json(404, {"error": "unknown path"})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "expected application/json"})
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if size < 0 or self.headers.get("Transfer-Encoding"):
                return self.send_json(411, {"error": "expected Content-Length"})
            if size > MAX_BODY:
                return self.send_json(413, {"error": "request exceeds 12 MiB"})
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("incomplete request")
            data = json.loads(
                raw.decode(), object_pairs_hook=unique, parse_constant=invalid_constant
            )
            # Reject unpaired surrogates and non-finite exponents before tokenization.
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            result = self.server.service.decide(data)
        except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError):
            return self.send_json(400, {"error": "invalid JSON input"})
        except ValueError as exc:
            return self.send_json(400, {"error": str(exc)})
        except (RuntimeError, ArithmeticError):
            return self.send_json(500, {"error": "inference failed"})
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0, help="loopback port, 0 picks a free port")
    args = parser.parse_args()
    service = Service(args.models)
    try:
        with HTTPServer(("127.0.0.1", args.port), Handler) as httpd:
            httpd.service = service
            print(f"Serving {MODEL} on http://127.0.0.1:{httpd.server_port}", flush=True)
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.model.gpu.close()


if __name__ == "__main__":
    main()
