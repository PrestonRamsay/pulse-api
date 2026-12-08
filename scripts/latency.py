"""Time real prediction requests against a running service (standard library only).

    python scripts/latency.py --url http://localhost:8000 --repeats 200

Reads the key from API_KEY. Sends the first Project 1 example row, after 10 warm-up calls,
one request at a time. Reports two numbers per call: the client's round trip (what the
mobile team sees, network and JSON included) and the server's own time from X-Process-Time-Ms.
"""

import argparse
import json
import os
import platform
import statistics
import time
import urllib.request
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "tests" / "data" / "project1_examples.json"
BAR_MS = 200.0  # the spec's bar for a single prediction (Project 1 ml_spec.md)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q / 100 * (len(values) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--repeats", type=int, default=200)
    args = ap.parse_args()

    body = json.dumps(json.loads(EXAMPLE.read_text())[0]["request"]).encode()
    req = urllib.request.Request(f"{args.url}/predict", data=body, method="POST", headers={
        "Content-Type": "application/json", "X-API-Key": os.environ["API_KEY"]})

    def call():
        t0 = time.perf_counter()
        with urllib.request.urlopen(req) as r:
            out = json.loads(r.read())
            server = float(r.headers["X-Process-Time-Ms"])
        return (time.perf_counter() - t0) * 1000, server, out

    for _ in range(10):
        call()
    client, server = [], []
    for _ in range(args.repeats):
        c, s, out = call()
        client.append(c)
        server.append(s)

    print(f"machine: {platform.processor() or platform.machine()} ({platform.system()} {platform.release()})")
    print(f"answer: {json.dumps(out)}")
    for name, v in [("round trip (client)", client), ("server time", server)]:
        print(f"{name:20s} n={len(v)}  median {statistics.median(v):6.2f} ms  "
              f"p95 {pct(v, 95):6.2f} ms  max {max(v):6.2f} ms")
    verdict = "PASS" if pct(client, 95) < BAR_MS else "FAIL"
    print(f"{verdict}: round-trip p95 {pct(client, 95):.2f} ms against the {BAR_MS:.0f} ms bar")


if __name__ == "__main__":
    main()
