#!/usr/bin/env python3
"""Quick manual check against a running server (default http://127.0.0.1:8000).

Start the API first:
    uvicorn main:app --reload --host 127.0.0.1 --port 8000
Then:
    python scripts/smoke_test.py
"""

from __future__ import annotations

import io
import os
import sys

import httpx
import numpy as np
from PIL import Image

BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")


def make_png() -> io.BytesIO:
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def main() -> int:
    print(f"Smoke test against {BASE}")
    with httpx.Client(timeout=120.0) as client:
        r = client.get(f"{BASE}/api/v1/health")
        print("health:", r.status_code, r.json())

        png = make_png()
        r = client.post(
            f"{BASE}/api/v1/predict",
            files={"file": ("probe.png", png, "image/png")},
        )
        print("predict:", r.status_code, r.json())

    print("OK — open the demo UI:", f"{BASE}/demo")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except httpx.ConnectError:
        print("Could not connect. Start the server: uvicorn main:app --reload --port 8000", file=sys.stderr)
        sys.exit(1)
