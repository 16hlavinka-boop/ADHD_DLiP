"""Configure and download the pupil dataset from Figshare."""

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSource:
    """Public Figshare source, with an optional mirror for the data file."""

    api_url: str = "https://api.figshare.com/v2"
    article_id: int = 7218725
    version: int = 3
    file_id: int = 14298953
    download_url: str | None = None
    timeout: float = 60

    @property
    def metadata_url(self) -> str:
        """Versioned metadata endpoint."""
        return (
            f"{self.api_url.rstrip('/')}/articles/{self.article_id}"
            f"/versions/{self.version}"
        )

    @property
    def identity(self) -> dict[str, str | int]:
        """Identify the data independently of a byte-identical download mirror."""
        return {
            "api_url": self.api_url.rstrip("/"),
            "article_id": self.article_id,
            "version": self.version,
            "file_id": self.file_id,
        }

    @property
    def key(self) -> str:
        """Stable identity stored with prepared metadata."""
        return json.dumps(self.identity, sort_keys=True)


DEFAULT_SOURCE = DatasetSource()


def _dataset_file(source: DatasetSource) -> dict[str, Any]:
    with urlopen(source.metadata_url, timeout=source.timeout) as response:
        metadata = json.load(response)
    if metadata["version"] != source.version:
        raise ValueError(f"Expected Figshare dataset version {source.version}.")
    for file in metadata["files"]:
        if file["id"] == source.file_id:
            name = file["name"]
            if Path(name).name != name or name in {"", ".", ".."}:
                raise ValueError("Metadata contains an invalid filename.")
            return dict(file, doi=metadata.get("doi"), license=metadata.get("license"))
    raise ValueError(f"The article does not contain file ID {source.file_id}.")


def _verify(path: Path, file: dict[str, Any]) -> None:
    if path.stat().st_size != file["size"]:
        raise ValueError(f"Unexpected file size for {path}.")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != file["computed_md5"]:
        raise ValueError(f"Checksum mismatch for {path}; remove it and retry.")


def download_dataset(
    output_dir: Path = Path("data/raw"),
    *,
    source: DatasetSource = DEFAULT_SOURCE,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Download (or resume) the source file and verify its size and checksum.

    URLs and identifiers come from ``source``. Source metadata are saved next
    to the file as JSON. Existing downloads are verified and reused.
    ``progress_callback`` receives the downloaded and total bytes.
    """
    file = _dataset_file(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / str(file["name"])
    destination.with_name(destination.name + ".json").write_text(
        json.dumps(file, indent=2) + "\n"
    )
    if destination.exists():
        _verify(destination, file)
        logger.info("Existing dataset verified: %s", destination)
        return destination

    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > file["size"]:
        raise ValueError(f"Partial file is too large; remove {partial} and retry.")

    if offset < file["size"]:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(
            (source.download_url or file["download_url"]), headers=headers
        )
        logger.info(
            "Downloading %s (%.2f GB), starting at byte %d",
            file["name"],
            file["size"] / 1_000_000_000,
            offset,
        )
        with urlopen(request, timeout=source.timeout) as response:
            if response.status == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an unexpected download range.")
            elif response.status == 200:
                offset = 0
            else:
                raise ValueError(f"Unexpected download status: {response.status}")
            with partial.open("ab" if offset else "wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    offset += len(chunk)
                    if progress_callback is not None:
                        progress_callback(offset, file["size"])

    _verify(partial, file)
    partial.replace(destination)
    logger.info("Download verified: %s", destination)
    return destination
