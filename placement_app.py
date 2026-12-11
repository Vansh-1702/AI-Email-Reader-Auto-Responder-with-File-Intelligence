"""Local-only web demo. Run: python placement_app.py --offline"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from placement.runtime import add_mode_arguments, make_assistant
from rag.notices import NoticeCatalog


def create_server(assistant, port=8501):
    lock = Lock()
    html = (Path(__file__).parent / "placement" / "ui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, payload, content_type="application/json; charset=utf-8"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=True).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host", "") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.valid_host():
                self.send(403, {"error": "Use the local app URL."})
            elif self.path == "/":
                self.send(200, html, "text/html; charset=utf-8")
            elif self.path == "/api/config":
                try:
                    catalog = NoticeCatalog(assistant.rag.cfg.kb_dir)
                    self.send(200, {"offline": assistant.offline, "as_of": assistant.rag.cfg.as_of,
                                    "collection": assistant.collection_profile,
                                    "students": assistant.students.choices() if assistant.collection_profile['is_demo'] else [],
                                    "notices": [catalog.describe(n) for n in catalog.active(assistant.rag.cfg.as_of)]})
                except Exception as exc:
                    self.send(500, {"error": str(exc)[:300]})
            else:
                self.send(404, {"error": "Not found"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if (not self.valid_host() or origin not in allowed_origins
                    or self.headers.get("Content-Type", "").split(";")[0] != "application/json"):
                self.send(403, {"error": "Use this app's local interface."})
                return
            if self.path != "/api/ask":
                self.send(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 18000:
                    raise ValueError("Request is too large or empty")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or set(data) - {"question", "student_id", "company", "want_email"}:
                    raise ValueError("Invalid request fields")
                if not isinstance(data.get("question"), str):
                    raise ValueError("Question must be text")
                for key in ("student_id", "company"):
                    if data.get(key) is not None and not isinstance(data[key], str):
                        raise ValueError("Invalid profile or company")
                if "want_email" in data and type(data["want_email"]) is not bool:
                    raise ValueError("want_email must be a boolean")
                with lock:
                    result = assistant.ask(**data)
                self.send(200, result.to_dict())
            except (ValueError, TypeError, KeyError) as exc:
                self.send(400, {"error": str(exc)[:300]})
            except Exception as exc:
                self.send(500, {"error": str(exc)[:300]})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_arguments(parser)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    assistant = make_assistant(offline=not args.online, as_of=args.as_of, initialize=not args.online, dataset=args.dataset)
    if not assistant.rag.ready:
        raise SystemExit("Build the online index first: python placement_setup.py --online")
    server = create_server(assistant, args.port)
    print(f"Placement Desk: http://127.0.0.1:{server.server_port}", flush=True)
    print(assistant.collection_profile['name'] + '. Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
