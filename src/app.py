import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent import AgentController


class AgentHttpController(BaseHTTPRequestHandler):
    """HTTP controller layer for Bible QA service."""

    agent_controller = AgentController()

    def _write_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._write_json(200, {"status": "ok"})
            return
        self._write_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/v1/ask":
            self._write_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            body_bytes = self.rfile.read(content_length)
            payload = json.loads(body_bytes.decode("utf-8") or "{}")
            question = payload.get("question", "")
            answer = self.agent_controller.ask(question)
            self._write_json(200, {"answer": answer})
        except ValueError as err:
            self._write_json(400, {"error": str(err)})
        except json.JSONDecodeError:
            self._write_json(400, {"error": "Invalid JSON body."})
        except Exception as err:
            self._write_json(500, {"error": f"Internal server error: {err}"})

    def log_message(self, format, *args):
        return


def run_http_service() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), AgentHttpController)
    print(f"Bible AI service running on {host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_http_service()
