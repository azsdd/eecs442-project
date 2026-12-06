"""Smoke test for the Gradio demo: start src/demo.py on a free local port, send photos through each engine with
the Gradio client, check that every answer names a bin or abstains, then stop the server.

  python -I src/smoke_test_demo.py [--engines twostage direct dinov2 clip] [--images a.jpg b.jpg]

Exit code 1 if the demo does not start or an engine returns no verdict.
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "data/um_campus_photos"
DEFAULT_IMAGES = [PHOTOS / "20261205_170412.jpg",   # plastic gallon jug (recycling)
                  PHOTOS / "20261205_174443.jpg",   # BPI compostable plate (compost)
                  PHOTOS / "DSCF6572.jpg"]          # geese on a lawn (no item)
VERDICTS = ("RECYCLING", "COMPOST", "LANDFILL", "Not sure")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+", default=["twostage", "direct", "dinov2", "clip"])
    ap.add_argument("--images", nargs="+", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # verdicts contain arrows; Windows consoles are cp1252

    import gradio
    from gradio_client import Client, handle_file

    port = free_port()
    log = Path(tempfile.mkdtemp()) / "demo.log"
    with log.open("w") as handle:
        proc = subprocess.Popen([sys.executable, "-I", str(ROOT / "src/demo.py"), "--port", str(port)],
                                stdout=handle, stderr=subprocess.STDOUT)
    failures = 0
    try:
        client, start = None, time.time()
        while client is None:
            if proc.poll() is not None:
                raise SystemExit(f"demo exited with code {proc.returncode}:\n{log.read_text(errors='replace')}")
            if time.time() - start > args.timeout:
                raise SystemExit(f"demo did not start within {args.timeout:.0f} s:\n{log.read_text(errors='replace')}")
            try:
                client = Client(f"http://127.0.0.1:{port}/", verbose=False)
            except Exception:
                time.sleep(2)
        print(f"gradio {gradio.__version__}: demo up after {time.time() - start:.0f} s on port {port}")
        for engine in args.engines:
            for image in args.images:
                t = time.time()
                verdict, _, _ = client.predict(handle_file(str(image)), engine, api_name="/classify")
                line = next((l.strip("# ") for l in verdict.splitlines() if any(v in l for v in VERDICTS)), "")
                item = next((l.replace("**Item type:** ", "") for l in verdict.splitlines() if "Item type" in l), "")
                ok = bool(line)
                failures += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {engine:9s} {image.name:24s} {time.time() - t:5.1f} s  {line}"
                      f"{'  | item: ' + item if item else ''}" + ("" if ok else f"\n     {verdict[:300]}"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
