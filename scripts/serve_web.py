"""Serve the static page and its pinned model assets over loopback."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {k for manifest in ("models", "tokenizers")
          for k in json.loads((ROOT / f"scripts/{manifest}.json").read_text())}


class WebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT / "web", **kwargs)

    def translate_path(self, path):
        route = urlsplit(path).path
        if route.startswith("/models/") and route[8:] in ASSETS:
            return str(ROOT / "data/models" / route[8:])
        if re.fullmatch(r"/tinylm/(?:model\.onnx|train\.json|batch[0-9]+/input_[0-9]+\.pb)", route):
            return str(ROOT / "data" / route[1:])
        return super().translate_path(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), WebHandler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
