"""Record the generation settings Gemini CLI 0.30.0 sends, against a local fake server.

Upstream ran Gemini CLI against the Gemini API with the CLI's own request settings.
Inspect's bridge doesn't pass them on (``inspect_swe``'s ``gemini_cli`` has no
``forward_generation_config``), so the harness sets them on the task instead
(``harness/agents.py``). This records them once, with no real model call: the CLI talks
to a local server that answers "OK" and keeps each request.

Install the CLI outside the repo first (it is about 500 MB with its dependencies):

    npm install --prefix <dir> --ignore-scripts @google/gemini-cli@0.30.0
    uv run python validation/harness/capture_gemini_cli.py --cli <dir>/node_modules/.bin/gemini

It writes ``gemini_cli_request.json`` next to this file: the path and
``generationConfig`` of each request, for the paper's model (``gemini-3.1-pro-preview``)
and ``gemini-3-pro-preview``. The CLI sends the second to ``gemini-3.1-pro-preview`` too,
with the same settings: temperature 1, top-p 0.95, top-k 64 and thought summaries, but no
thinking level, so the model's own default applies.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
OUT = HERE / "gemini_cli_request.json"
MODELS = ("gemini-3.1-pro-preview", "gemini-3-pro-preview")
REPLY = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "OK"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 1, "totalTokenCount": 11},
}
SETTINGS = {
    # No telemetry, usage statistics or update checks leave the machine.
    "usageStatisticsEnabled": False,
    "privacy": {"usageStatisticsEnabled": False},
    "telemetry": {"enabled": False},
    "general": {"disableAutoUpdate": True},
}


def _server(requests: list[dict[str, Any]]) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            del args

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw) if raw else {}
            requests.append({"path": self.path, "generationConfig": body.get("generationConfig")})
            reply = json.dumps(REPLY)
            stream = "alt=sse" in self.path
            out = (f"data: {reply}\r\n\r\n" if stream else reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return HTTPServer(("127.0.0.1", 0), Handler)


def capture(cli: Path, model: str) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    server = _server(requests)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as home:
        (Path(home) / ".gemini").mkdir()
        (Path(home) / ".gemini" / "settings.json").write_text(json.dumps(SETTINGS))
        env = {
            "PATH": os.environ["PATH"],
            "HOME": home,
            "GEMINI_API_KEY": "fake",
            "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{server.server_port}",
            "GEMINI_TELEMETRY_ENABLED": "false",
            "CI": "true",
        }
        subprocess.run(
            [str(cli), "-m", model, "--yolo", "-p", "Reply with OK."],
            cwd=home,
            env=env,
            check=True,
            capture_output=True,
            timeout=120,
        )
    server.shutdown()
    return requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True, help="the installed gemini binary")
    args = parser.parse_args()
    version = subprocess.run(
        [str(args.cli), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    result = {"gemini_cli": version, "requests": {m: capture(args.cli, m) for m in MODELS}}
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
