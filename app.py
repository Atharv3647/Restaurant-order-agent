"""Web interface for the order agent. Run: python app.py  then open http://127.0.0.1:8000"""
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import db
from restaurant_agent import build_graph, initial_state

PAGE = Path(__file__).with_name("index.html")


class Order:
    """One order: runs the graph in a thread and talks to it through two queues."""

    def __init__(self):
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.done = False
        threading.Thread(target=self._run, daemon=True).start()

    def _get_input(self, _):
        self.outbox.put(None)  # None = "your turn"
        text = self.inbox.get()
        if text is None:
            raise SystemExit  # order was replaced by a new one
        return text

    def _run(self):
        try:
            build_graph().invoke(initial_state(), {"recursion_limit": 60, "configurable": {
                "get_input": self._get_input, "emit": self.outbox.put}})
        except Exception as e:
            self.outbox.put(f"Something went wrong: {e}. Check that Ollama is running.")
        self.done = True
        self.outbox.put(None)

    def replies(self):
        lines = []
        while (line := self.outbox.get(timeout=300)) is not None:
            lines.append(line)
        return {"replies": lines, "done": self.done,
                "menu": [d for d, qty in db.get_menu().items() if qty > 0]}


order = None
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def send(self, body: bytes, kind: str):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.send(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        global order
        # JSON only, so other websites can't post to this local server
        if self.headers.get("Content-Type") != "application/json":
            return self.send_error(415)
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        with lock:
            if self.path == "/start":
                if order:
                    order.inbox.put(None)
                order = Order()
            elif self.path == "/send" and order and not order.done:
                order.inbox.put(str(data.get("text", "")))
            else:
                return self.send_error(409)
            result = order.replies()
        self.send(json.dumps(result).encode(), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()