"""Локальный сайт для классификации русскоязычной прозы."""

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import joblib

ROOT = Path(__file__).resolve().parent
if __package__:
    from ..genre_model import MIN_WORDS, predict_text
else:
    sys.path.insert(0, str(ROOT.parent))
    from genre_model import MIN_WORDS, predict_text

MAX_REQUEST_BYTES = 3_000_000
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class GenreServer(ThreadingHTTPServer):
    def __init__(self, address, bundle):
        super().__init__(address, GenreHandler)
        self.bundle = bundle


class GenreHandler(BaseHTTPRequestHandler):
    def reply(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, data, status=HTTPStatus.OK):
        self.reply(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/info":
            stats = self.server.bundle["stats"]
            self.json_reply({key: stats[key] for key in ("texts", "authors", "genres")} | {"min_words": MIN_WORDS})
            return
        if path not in ASSETS:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        filename, content_type = ASSETS[path]
        self.reply((ROOT / "site" / filename).read_bytes(), content_type)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.json_reply({"error": "Некорректный запрос."}, HTTPStatus.BAD_REQUEST)
            return
        if length > MAX_REQUEST_BYTES:
            self.json_reply({"error": "Текст слишком большой. Вставьте отрывок."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        if length <= 0:
            self.json_reply({"error": "Добавьте текст для анализа."}, HTTPStatus.BAD_REQUEST)
            return
        try:
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                raise ValueError("Добавьте текст для анализа.")
            result = predict_text(self.server.bundle, data["text"])
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.json_reply({"error": "Некорректный запрос."}, HTTPStatus.BAD_REQUEST)
            return
        except ValueError as error:
            self.json_reply({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self.json_reply(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    model_path = ROOT / "model.joblib"
    if not model_path.is_file():
        parser.exit(1, "Сначала обучите модель командой python exam3/train.py из корня репозитория.\n")
    bundle = joblib.load(model_path)
    with GenreServer((options.host, options.port), bundle) as server:
        print(f"Сайт открыт по адресу http://{options.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
