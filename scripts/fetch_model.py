# SPDX-License-Identifier: AGPL-3.0-or-later
"""Download the 191-class ONNX detector from this repository's release assets."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import requests

REPO = "borealisalastor-byte/ai-vision-lab"
TAG = "v2.0.0"
ASSETS = {"omni191.onnx": (50_827_428, "baede541bb2d2856156abb9c1ad0eb2988acd2432c051e86760909c70a256ab8"),
          "coco.onnx": (10_930_182, "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b")}
ASSET = "omni191.onnx"
EXPECTED_SIZE = 50_827_428
EXPECTED_SHA256 = "baede541bb2d2856156abb9c1ad0eb2988acd2432c051e86760909c70a256ab8"


def _headers(accept: str) -> dict[str, str]:
    headers = {"Accept": accept}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _asset_url(name: str) -> str:
    api = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
    response = requests.get(api, headers=_headers("application/vnd.github+json"), timeout=30)
    response.raise_for_status()
    for asset in response.json().get("assets", []):
        if asset["name"] == name:
            return str(asset["id"])
    raise SystemExit(f"{name} not found in release {TAG}")


def download(target: Path, name: str = "omni191.onnx", force: bool = False) -> Path:
    expected = ASSETS[name]
    if target.exists() and not force:
        if hashlib.sha256(target.read_bytes()).hexdigest() == expected[1]:
            print(f"[model] already present: {target}")
            return target

    target.parent.mkdir(parents=True, exist_ok=True)
    asset_id = _asset_url(name)
    url = f"https://api.github.com/repos/{REPO}/releases/assets/{asset_id}"
    print(f"[model] downloading {name} ({expected[0] / 1e6:.1f} MB)")

    with requests.get(url, headers=_headers("application/octet-stream"), stream=True, timeout=300) as response:
        response.raise_for_status()
        with open(target, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)

    size = target.stat().st_size
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if size != expected[0] or digest != expected[1]:
        target.unlink(missing_ok=True)
        raise SystemExit(f"checksum mismatch: size={size} sha256={digest}")

    print(f"[model] verified sha256={digest[:16]}… size={size}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the 191-class detector")
    parser.add_argument("--target", type=Path, default=Path("models"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        for name in ASSETS:
            download(args.target / name, name=name, force=args.force)
    except requests.RequestException as error:
        print(f"[model] download failed: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()