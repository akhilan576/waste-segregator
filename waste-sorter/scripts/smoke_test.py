"""Post-deploy smoke test: checks the live service, not the code.

Usage:
    python scripts/smoke_test.py                       # localhost:7860
    python scripts/smoke_test.py --url https://my-app  # deployed instance

Exits non-zero on the first failure so it can gate a deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def request(url: str, data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.status, response.read(), dict(response.headers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--image", type=Path, default=ROOT / "assets" / "examples" / "glass.jpg")
    parser.add_argument("--retries", type=int, default=12)
    parser.add_argument("--delay", type=float, default=5.0)
    args = parser.parse_args()

    base = args.url.rstrip("/")

    # 1) readiness, with retries for cold starts
    for attempt in range(1, args.retries + 1):
        try:
            status, body, _ = request(f"{base}/healthz")
            health = json.loads(body)
            if status == 200 and health.get("status") == "ok":
                print(f"healthz OK after {attempt} attempt(s): {health}")
                break
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            last = exc
        if attempt == args.retries:
            sys.exit(f"healthz never became ready: {last}")
        time.sleep(args.delay)

    # 2) prediction endpoint
    if not args.image.exists():
        sys.exit(f"test image missing: {args.image}")
    boundary = "----smoketest"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{args.image.name}"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + args.image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

    status, body, _ = request(
        f"{base}/predict",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    if status != 200:
        sys.exit(f"/predict returned {status}: {body[:300]}")

    result = json.loads(body)
    for key in ("label", "confidence", "abstain", "top", "latency_ms"):
        if key not in result:
            sys.exit(f"/predict response missing {key!r}: {result}")
    if not 0.0 <= result["confidence"] <= 1.0:
        sys.exit(f"confidence out of range: {result['confidence']}")

    print(f"/predict OK: {json.dumps(result, indent=2)}")
    print(f"\nSmoke test passed for {base}")


if __name__ == "__main__":
    main()
