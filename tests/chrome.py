"""Opens a page of tests/ in a headless Chrome and returns what it posts back."""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def find() -> str | None:
    named = [shutil.which(n) for n in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")]
    return os.environ.get("CHROME") or next((n for n in named if n), None) or (MAC if os.path.exists(MAC) else None)


# Without a GPU, as in CI, a Vulkan that runs on the processor does the work: Chrome's own, or Mesa's. Which
# flags reach it depends on the version, so run() keeps the first set whose adapter survives the work.
SOFTWARE = [
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--disable-vulkan-surface"],
    ["--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    ["--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist"],
]


def run(jobs: dict, timeout: float = 240, page: str = "gpu.html") -> dict:
    if not os.environ.get("EXACTUS_SOFTWARE_GPU"):
        return _run(jobs, timeout, [], page)
    if page != "gpu.html":
        return _run(jobs, timeout, ["--no-sandbox", *SOFTWARE[1]], page)    # the page falls back to JavaScript if this one is refused
    for flags in SOFTWARE:
        out = _run(jobs, timeout, ["--no-sandbox", *flags], page)
        died = any(re.search("Instance (dropped|reference no longer exists)", r.get("error", "")) for r in out["results"].values())    # Chrome's GPU process crashed: not an answer
        if (out["adapter"] and not died) or "error" in out:
            break
    return out


def _run(jobs: dict, timeout: float, extra: list[str], page: str) -> dict:
    done, answer = threading.Event(), {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

        def __init__(self, *a):
            super().__init__(*a, directory=str(ROOT))

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/jobs":
                return super().do_GET()
            body = json.dumps(jobs).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            answer.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    flags = ["--headless=new", "--no-first-run", "--no-default-browser-check", "--disable-background-timer-throttling", "--enable-unsafe-webgpu", *extra]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        chrome = subprocess.Popen([find(), *flags, f"--user-data-dir={home}", f"http://127.0.0.1:{server.server_port}/tests/{page}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not done.wait(timeout):
                raise TimeoutError("Chrome did not answer")
        finally:
            chrome.terminate()
            chrome.wait(20)
            server.shutdown()
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer
