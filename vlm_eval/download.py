"""The files the project gets from the internet: the models (./run.sh setup) and nuScenes (./run.sh data)."""
import hashlib
import sys
import tarfile
import time
from pathlib import Path

import requests

from vlm_eval import config


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def size(path):
    return path.stat().st_size if path.exists() else 0


def receive(url, part):
    """Add the missing bytes of a file to what is already on disk, with a line of progress every 500 MB."""
    with requests.get(url, stream=True, timeout=20, headers={"Range": f"bytes={size(part)}-"}) as reply:
        if reply.status_code == 416:   # nothing is missing
            return
        reply.raise_for_status()
        done = size(part) if reply.status_code == 206 else 0
        total = done + int(reply.headers.get("Content-Length", 0))
        with part.open("ab" if done else "wb") as out:
            for block in reply.iter_content(1 << 20):
                out.write(block)
                done += len(block)
                if done // 500_000_000 > (done - len(block)) // 500_000_000:
                    print(f"  {part.stem}: {done / 1e6:.0f} of {total / 1e6:.0f} MB")


def fetch(url, path, expected_sha256=None):
    """Download a file. It gets its name only when complete, and a broken download goes on where it stopped."""
    part, wait = path.with_name(path.name + ".part"), 1
    part.parent.mkdir(parents=True, exist_ok=True)
    while True:
        have = size(part)
        try:
            receive(url, part)
            break
        except requests.RequestException as error:
            if getattr(error.response, "status_code", 500) < 500:
                raise SystemExit(f"{url}: {error}")
            wait = 2 if size(part) > have else 2 * wait   # seconds: longer while the download makes no progress
            if wait > 64:
                raise SystemExit(f"{url}: no progress for two minutes ({error}). Run this step again to continue it.")
            print(f"  {path.name}: stopped at {size(part) / 1e6:.0f} MB ({type(error).__name__}), going on in {wait} s")
            time.sleep(wait)
    if expected_sha256 and sha256(part) != expected_sha256:
        part.unlink()
        raise SystemExit(f"{url}: the sha256 differs from config.yaml")
    part.rename(path)


def model_files(cfg):
    for model in cfg["models"]["vlms"].values():
        yield model["repo"], model["file"], model["sha256"]
        yield model["repo"], model["mmproj"], model["mmproj_sha256"]
    embedding = cfg["models"]["embedding"]
    yield embedding["repo"], embedding["file"], embedding["sha256"]


def models(cfg):
    """Download the model files that are missing, and check the hash of every file."""
    for repo, name, expected in model_files(cfg):
        path, source = Path(cfg["paths"]["models"], name), "already in the volume"
        if not path.exists():
            fetch(f"https://huggingface.co/{repo}/resolve/main/{name}", path, expected)
            source = f"downloaded from {repo}"
        if sha256(path) != expected:
            raise SystemExit(f"{name}: the sha256 differs from config.yaml")
        print(f"  {name}: {path.stat().st_size / 1e6:.0f} MB, sha256 {expected[:12]}… matches, {source}")


def dataset(cfg):
    """Use the local copy of nuScenes if there is one, otherwise download and extract it."""
    root, version, url = Path(cfg["paths"]["nuscenes_root"]), cfg["dataset"]["version"], cfg["dataset"]["url"]
    if (root / version / "scene.json").exists():
        print(f"  nuScenes {version}: using the local copy in {root}")
        return
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} is not empty but has no {version}/scene.json. Complete it or move it away.")
    archive, partial = root.with_name(root.name + ".tgz"), root.with_name(root.name + ".partial")
    if not archive.exists():
        print(f"  nuScenes {version}: downloading {url} (4.2 GB)")
        fetch(url, archive)
    print("  extracting everything but sweeps/, the frames without annotations, which the project does not use")
    with tarfile.open(archive) as tar:
        tar.extractall(partial, (member for member in tar if not member.name.startswith("sweeps")), filter="data")
    partial.rename(root)
    archive.unlink()
    print(f"  nuScenes {version}: downloaded to {root}")


if __name__ == "__main__":
    {"models": models, "data": dataset}[sys.argv[1]](config.load())
