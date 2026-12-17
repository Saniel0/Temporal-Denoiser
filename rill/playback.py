"""Serve the verified comparison reels on loopback. Python standard library only."""

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from src.video_paths import DAND_SETS, RILL

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / RILL
INDEX = ROOT / "rill/results/screening.js"
PREFIX = "window.films = "
DEFAULT_PORT = 8765


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index():
    from PIL import Image

    from rill.screening import CROPS, DETAIL, FULL, MODELS, WEIGHTS
    from src.data.dataset import capture_signature
    from src.rendering.scenarios import SCENARIOS

    selection = json.loads((WEIGHTS / "selection.json").read_text())
    for name in MODELS:
        if sha(WEIGHTS / (name + ".pt")) != selection[name]["sha256"]:
            raise ValueError(name)
    records = []
    for detail, ids in [(True, sorted(CROPS)), (False, range(1, 17))]:
        for num in ids:
            (scene,) = [s for s in SCENARIOS if s.startswith(f"{num:02d}_")]
            stem = ("detail_" if detail else "full_") + scene
            dest = MEDIA / stem
            info = json.loads((dest / "info.json").read_text())
            movie = dest / "grid.mp4"
            png = dest / "frame79.png"
            with Image.open(png) as poster:
                size = list(poster.size)
                poster.verify()
            if (
                info["scene"] != scene
                or info["source"]
                != capture_signature(ROOT / "data/test" / (scene + ".npz"))
                or info["weights"] != selection
                or info["sha256"] != sha(movie)
                or info["poster_sha256"] != sha(png)
                or info["order"] != list(DETAIL if detail else FULL)
                or info["frames"] != 120
                or info["fps"] != 24
                or info["size"] != size
                or info["columns"] != (4 if detail else len(FULL))
                or info["side"] != (448 if detail else 512)
                or size != ([1792, 1040] if detail else [2560, 616])
                or info["crop"] != (list(CROPS[num]) if detail else None)
            ):
                raise ValueError(stem)
            del info["weights"]
            records.append(dict(info, stem=stem, bytes=movie.stat().st_size))
    if len({r["sha256"] for r in records}) != 20:
        raise ValueError("Incomplete or repeated movies")
    INDEX.write_text(PREFIX + json.dumps(records, indent=2) + "\n")
    print(
        "Verified",
        len(records),
        "movies,",
        sum(r["frames"] for r in records),
        "frames,",
        sum(r["bytes"] for r in records),
        "bytes",
    )


def media_files():
    records = json.loads(INDEX.read_text()[len(PREFIX) :])
    files = {
        "/": ROOT / "rill/screening.html",
        "/rill/screening.html": ROOT / "rill/screening.html",
        "/rill/results/screening.js": INDEX,
        "/results/screening.js": INDEX,
    }
    for r in records:
        if not re.fullmatch(r"(?:detail|full)_[0-9]{2}_[a-z0-9_]+", r["stem"]):
            raise ValueError("Invalid movie name")
        for filename in ("grid.mp4", "frame79.png"):
            path = MEDIA / r["stem"] / filename
            if path.resolve() != path or not path.is_file():
                raise FileNotFoundError(path)
            files["/" + path.relative_to(ROOT).as_posix()] = path
    # A checkout with only Rill renders can still use the viewer.
    other = INDEX.with_name("dand.js")
    if other.is_file():
        available = {}
        for r in json.loads(other.read_text()[len("window.dand = ") :]):
            stem = r["stem"]
            if not re.fullmatch(
                r"(?:standard|hybrid)_[0-9]{2}_[a-z0-9_]+_[14]spp", stem
            ):
                raise ValueError(stem)
            family, key = stem.split("_", 1)
            folder = ROOT / DAND_SETS[family]
            path = folder / (key + ".mp4")
            if (
                path.resolve() != path
                or not path.is_file()
                or path.stat().st_size != r["bytes"]
            ):
                break
            available["/video/" + stem + ".mp4"] = path
        else:
            files.update(available)
            files["/rill/results/dand.js"] = other
            files["/results/dand.js"] = other
    return files


def interval(value, size):
    if not value:
        return 0, size
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
    if not m or not any(m.groups()):
        raise ValueError(value)
    a, b = m.groups()
    if not a:
        start = max(0, size - int(b))
        end = size
    else:
        start = int(a)
        end = min(size, int(b) + 1) if b else size
    if start >= end:
        raise ValueError(value)
    return start, end


class Player(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def serve(self, body):
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.send_error(403)
        path = self.server.files.get(urlsplit(self.path).path)
        if path is None:
            return self.send_error(404)
        size = path.stat().st_size
        value = self.headers.get("Range")
        try:
            a, b = interval(value, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206 if value else 200)
        if value:
            self.send_header("Content-Range", f"bytes {a}-{b - 1}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Type",
            {
                ".html": "text/html; charset=utf-8",
                ".mp4": "video/mp4",
                ".png": "image/png",
                ".js": "application/javascript",
            }[path.suffix],
        )
        self.end_headers()
        if body:
            try:
                with path.open("rb") as f:
                    f.seek(a)
                    while a < b:
                        block = f.read(min(1024 * 512, b - a))
                        if not block:
                            break
                        self.wfile.write(block)
                        a += len(block)
            except (BrokenPipeError, ConnectionResetError):
                return


def serve(port, pipe):
    with ThreadingHTTPServer(("127.0.0.1", port), Player) as http:
        http.files = media_files()
        print(f"http://127.0.0.1:{port}/rill/screening.html", flush=True)
        if pipe:
            # SSH closes stdin when the viewer launcher stops.
            import threading

            def close_on_eof():
                sys.stdin.buffer.read()
                http.shutdown()

            threading.Thread(target=close_on_eof, daemon=True).start()
        http.serve_forever()


def connect(host, alias, port):
    if host.startswith("-"):
        raise ValueError(host)
    with socket.socket() as test:
        test.bind(("127.0.0.1", port))
    cmd = [
        "ssh",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=15",
    ]
    if alias:
        cmd += ["-o", "HostKeyAlias=" + alias]
    cmd += [
        "-L",
        f"127.0.0.1:{port}:127.0.0.1:{port}",
        host,
        f"cd ~/Temporal-Denoiser && .venv/bin/python -m rill.playback --pipe --port {port}",
    ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as tunnel:
        try:
            url = f"http://127.0.0.1:{port}/rill/screening.html"
            if tunnel.stdout.readline().strip() != url:
                raise RuntimeError(
                    "The render host did not start the comparison viewer"
                )
            print(url, flush=True)
            webbrowser.open(url)
            input("Press Return to close the viewer. ")
        finally:
            tunnel.stdin.close()
            try:
                tunnel.wait(timeout=6)
            except subprocess.TimeoutExpired:
                tunnel.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--index", action="store_true")
    mode.add_argument("--ssh")
    mode.add_argument("--pipe", action="store_true")
    p.add_argument("--host-key-alias")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()
    if args.index:
        index()
    elif args.ssh:
        connect(args.ssh, args.host_key_alias, args.port)
    else:
        serve(args.port, args.pipe)
