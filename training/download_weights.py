"""Download ImageNet-pretrained weights for the candidate models into pretrained/.

Usage (from the repository root):
    python training/download_weights.py                 # all candidates
    python training/download_weights.py efficientnet_b0 # just one

Each file name ends in the first 8 characters of its SHA-256, which is checked
after download.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

from config import PRETRAINED, WEIGHTS_DIR


def weights_path(model_name: str) -> Path:
    return WEIGHTS_DIR / PRETRAINED[model_name].rsplit("/", 1)[1]


def sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def download(model_name: str) -> Path:
    url = PRETRAINED[model_name]
    dest = weights_path(model_name)
    expected = dest.stem.rsplit("-", 1)[1]
    if dest.exists() and sha256_prefix(dest) == expected:
        print(f"ok        {dest.name}")
        return dest
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"download  {url}")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    got = sha256_prefix(tmp)
    if got != expected:
        tmp.unlink()
        raise RuntimeError(f"{dest.name}: SHA-256 starts with {got}, expected {expected}")
    tmp.replace(dest)
    print(f"saved     {dest}")
    return dest


if __name__ == "__main__":
    names = sys.argv[1:] or list(PRETRAINED)
    unknown = [n for n in names if n not in PRETRAINED]
    if unknown:
        sys.exit(f"Unknown model(s): {unknown}. Choose from {list(PRETRAINED)}")
    for n in names:
        download(n)
