"""Serve the local bench or evaluate an exported trajectory from the CLI."""

import argparse
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock, Thread
from urllib.parse import urlsplit
from uuid import uuid4

from generate import CASES, DEFAULTS, ROOT, run_options
from trajectory import MAX_BYTES, evaluate, read_trajectory

HERE = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


@dataclass
class Job:
    path: Path
    status: str = "starting"
    log: deque = field(default_factory=lambda: deque(maxlen=18))
    revision: int = 0
    process: subprocess.Popen | None = None

    @property
    def data(self):
        finished = self.path / "trajectory.json"
        return finished if finished.exists() else self.path / "live.json"

    def info(self):
        return dict(status=self.status, revision=self.revision, log=list(self.log))


class Bench:
    def __init__(self, directory):
        self.directory = directory
        self.jobs = {}
        self.lock = Lock()

    def start(self, body):
        if not isinstance(body, dict) or set(body) != {"case", "options"}:
            raise ValueError("Provide a case and run options.")
        case = body["case"]
        options = run_options(case, body["options"])
        with self.lock:
            if any(job.status in ("starting", "running") for job in self.jobs.values()):
                raise ValueError("A simulation is already running.")
            key = uuid4().hex
            job = self.jobs[key] = Job(self.directory / key)
        Thread(target=self.run, args=(job, case, options), daemon=True).start()
        return key

    def run(self, job, case, options):
        try:
            job.path.mkdir(parents=True)
            command = [sys.executable, "-u", str(HERE / "generate.py"), case,
                       "--output", str(job.path / "trajectory.json"),
                       "--live-output", str(job.path / "live.json")]
            for key, value in options.items():
                command.extend((f"--{key}", str(value)))
            with self.lock:
                process = job.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, errors="replace")
                job.status = "running"
            with process.stdout, (job.path / "run.log").open("w") as retained:
                for line in process.stdout:
                    retained.write(line)
                    retained.flush()
                    with self.lock:
                        job.log.append(line.rstrip()[:600])
                        if line.startswith("step "):
                            job.revision += 1
            result = process.wait()
            with self.lock:
                job.status = "complete" if result == 0 else "failed"
                job.revision += 1
        except OSError as error:
            with self.lock:
                job.log.append(str(error))
                job.status = "failed"
                job.revision += 1

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                if job.process is not None and job.process.poll() is None:
                    job.process.terminate()


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content, mime, *, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(content)

    def json(self, status, value, *, filename=None):
        self.send(status, json.dumps(value, separators=(",", ":"), allow_nan=False).encode(),
                  "application/json", filename=filename)

    def view(self, path):
        data = read_trajectory(path)
        self.json(200, dict(trajectory=data, evaluation=evaluate(data, profiles=True)))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, mime = ASSETS[path]
            self.send(200, (HERE / "site" / name).read_bytes(), mime)
            return
        parts = path.strip("/").split("/")
        try:
            if len(parts) == 4 and parts[:2] == ["api", "sample"] and parts[2] in CASES:
                case, action = parts[2:]
                sample = HERE / "samples" / f"{case}.json.gz"
                if action == "view":
                    self.view(sample)
                    return
                if action == "download":
                    self.json(200, read_trajectory(sample), filename=f"{case}.json")
                    return
            if len(parts) in (3, 4) and parts[:2] == ["api", "jobs"]:
                with self.server.bench.lock:
                    job = self.server.bench.jobs.get(parts[2])
                    info = job.info() if job else None
                if job is not None:
                    if len(parts) == 3:
                        self.json(200, info)
                        return
                    if parts[3] == "view":
                        self.view(job.data)
                        return
                    if parts[3] == "download":
                        self.json(200, read_trajectory(job.data), filename="trajectory.json")
                        return
        except FileNotFoundError:
            self.json(404, {"error": "A trajectory is not available yet."})
            return
        except (ValueError, TypeError, OverflowError) as error:
            self.json(422, {"error": str(error)})
            return
        self.json(404, {"error": "Unknown resource."})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.json(403, {"error": "This bench accepts local page requests."})
            return
        if self.headers.get_content_type() != "application/json":
            self.json(415, {"error": "Send JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            bound = 8192 if self.path == "/api/jobs" else MAX_BYTES
            if not 0 < length <= bound:
                self.json(413, {"error": "The request is empty or exceeds its size limit."})
                return
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/evaluate":
                self.json(200, dict(trajectory=data, evaluation=evaluate(data, profiles=True)))
            elif self.path == "/api/jobs":
                self.json(202, {"job": self.server.bench.start(data)})
            else:
                self.json(404, {"error": "Unknown endpoint."})
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            self.json(422, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    cli = commands.add_parser("evaluate", help="Print metrics for a .json or .json.gz trajectory.")
    cli.add_argument("trajectory", type=Path)
    app = commands.add_parser("serve", help="Start the interactive bench on loopback.")
    app.add_argument("--port", type=int, default=8769)
    app.add_argument("--run-dir", type=Path, default=ROOT / "export" / "reference1d")
    args = parser.parse_args()
    if args.mode == "evaluate":
        try:
            print(json.dumps(evaluate(read_trajectory(args.trajectory)), indent=2, allow_nan=False))
        except (OSError, ValueError, TypeError, OverflowError) as error:
            parser.exit(1, f"{error}\n")
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.bench = Bench(args.run_dir.resolve())
        print(f"Reference Flow Lab at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.bench.close()


if __name__ == "__main__":
    main()
