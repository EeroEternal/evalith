"""Run a local SSE replay against Evalith and a sibling Nebula Rust checkout."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from evalith.client import OpenAIEndpointClient
from evalith.runner import compute_goodput_summary
from evalith.schema import SloSpec


def check_parity(nebula: Path) -> None:
    chunk_stop = (
        'data: {"id":"c1","object":"chat.completion.chunk","choices":'
        '[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}\n\n'
    )
    chunk_abort = chunk_stop.replace('"finish_reason":"stop"', '"finish_reason":"abort"')
    chunk_err = 'data: {"error":{"message":"backend oom","type":"server_error"}}\n\n'
    streams = {
        "/stop_done": (chunk_stop + "data: [DONE]\n\n").encode("utf-8"),
        "/abort_done": (chunk_abort + "data: [DONE]\n\n").encode("utf-8"),
        "/stop_eof": chunk_stop.encode("utf-8"),
        "/abort_stop_done": (chunk_abort + chunk_stop + "data: [DONE]\n\n").encode("utf-8"),
        "/stop_error_done": (chunk_stop + chunk_err + "data: [DONE]\n\n").encode("utf-8"),
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = streams[self.path]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    slo = SloSpec(ttft_ms=1000.0)
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{port}", model="qwen4")
        results: dict[str, tuple[bool, int]] = {}
        for route in streams:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{route}",
                data=b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"stream":true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = client._execute_streaming(req, time.perf_counter())
            gp = compute_goodput_summary([res], wall_s=1.0, slo=slo)
            results[route] = (res.ok, gp.slo_passing_requests)
    finally:
        srv.shutdown()
        srv.server_close()

    expected_results = {
        "/stop_done": (True, 1),
        "/abort_done": (False, 0),
        "/stop_eof": (False, 0),
        "/abort_stop_done": (False, 0),
        "/stop_error_done": (False, 0),
    }
    if results != expected_results:
        raise AssertionError(results)
    actual = nebula_sse(nebula, streams)
    expected = {
        route: "Met" if outcome == (True, 1) else "Failed" for route, outcome in results.items()
    }
    if actual != expected:
        raise AssertionError((actual, expected))
    print(f"[PASS] R33 / R39: Evalith vs Nebula Rust: {actual}")


def nebula_sse(nebula: Path, streams: dict[str, bytes]) -> dict[str, str]:
    # Use the exact rlibs emitted by Cargo for this build, never stale glob results.
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "--lib",
            "-p",
            "gateway",
            "-p",
            "router",
            "--message-format=json-render-diagnostics",
        ],
        cwd=nebula,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    libs = {}
    for line in build.stdout.splitlines():
        artifact = json.loads(line)
        if artifact["reason"] != "compiler-artifact":
            continue
        name = artifact["target"]["name"]
        if name in {"gateway", "router"}:
            for path in artifact["filenames"]:
                if path.endswith(".rlib"):
                    libs[name] = Path(path)
    source = r"""
use gateway::metrics::{GoodputObservation, GoodputSloConfig};
use std::io::{self, Read};
fn main() -> io::Result<()> {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    let mut tracker = router::SseDecodeTracker::default();
    tracker.feed(&bytes);
    let obs = GoodputObservation::from_sse_tracker(&tracker, true, Some(0.01), None, Some(0.02));
    let slo = GoodputSloConfig {
        ttft_slo_secs: Some(1.0), tpot_slo_secs: None, e2el_slo_secs: None,
        max_sse_gap_p99_secs: None, max_sse_gap_secs: None,
    };
    println!("{:?}", slo.classify(&obs));
    Ok(())
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "nebula-sse"
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-L",
                f"dependency={libs['router'].parent / 'deps'}",
                "--extern",
                f"gateway={libs['gateway']}",
                "--extern",
                f"router={libs['router']}",
                "-o",
                str(exe),
                "-",
            ],
            input=source,
            text=True,
            check=True,
            cwd=nebula,
        )
        return {
            key: subprocess.check_output([exe], input=data).decode().strip()
            for key, data in streams.items()
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nebula", type=Path, help="Path to the Nebula workspace")
    check_parity(parser.parse_args().nebula.resolve())
