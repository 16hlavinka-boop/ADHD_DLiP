"""Download the published TimEE weights: one fixed version, verified by checksum."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

from adhd_dlip.services.artifacts import atomic_write

REPOSITORY = "liamsbhoo/timee"
REVISION = "2e47acd6995d641b9ecb4b4a6fd6f9f37f7ea93e"
SHA256 = "98462c59493d9657ed77cfdcf8fd2f754ca39680cbc798b8ef257ef5ca3bce0a"
FILENAME = "model.safetensors"  # the name the timee package looks for


def download_weights(output_dir: Path = Path("data/timee")) -> Path:
    """Return the folder with the weights, downloading them (18 MB) when missing."""
    path = output_dir / FILENAME
    if path.is_file():
        _verify(path.read_bytes(), path)
        return output_dir
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FILENAME}"
    with urlopen(url, timeout=60) as response:
        content = response.read()
    _verify(content, path)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(path, content)
    return output_dir


def _verify(content: bytes, path: Path) -> None:
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Checksum mismatch for {path}; remove it and retry.")
