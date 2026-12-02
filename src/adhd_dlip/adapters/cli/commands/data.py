"""One CLI entry point for the data preparation workflow."""

from pathlib import Path
from typing import Annotated

import typer

from adhd_dlip.services.parsing import prepare_dataset
from adhd_dlip.services.parsing.download import DEFAULT_SOURCE, DatasetSource


def command(
    input_path: Annotated[
        Path | None,
        typer.Option("--input", exists=True, help="MATLAB, Parquet, or prepared data."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(help="Prepared output; defaults to DATA_DIR/prepared."),
    ] = None,
    data_dir: Annotated[Path, typer.Option(help="Root for all cached data.")] = Path(
        "data"
    ),
    url: Annotated[
        str | None, typer.Option(help="Override the file download URL, e.g. a mirror.")
    ] = None,
    api_url: Annotated[
        str, typer.Option(help="Figshare API base URL.")
    ] = DEFAULT_SOURCE.api_url,
    article_id: Annotated[
        int, typer.Option(min=1, help="Figshare article identifier.")
    ] = DEFAULT_SOURCE.article_id,
    dataset_version: Annotated[
        int, typer.Option(min=1, help="Figshare dataset version.")
    ] = DEFAULT_SOURCE.version,
    file_id: Annotated[
        int, typer.Option(min=1, help="File identifier within the article.")
    ] = DEFAULT_SOURCE.file_id,
    timeout: Annotated[
        float, typer.Option(min=0.1, help="Network timeout in seconds.")
    ] = DEFAULT_SOURCE.timeout,
) -> None:
    """Prepare the dataset, reusing existing files and detecting their format."""
    source = DatasetSource(
        api_url=api_url,
        article_id=article_id,
        version=dataset_version,
        file_id=file_id,
        download_url=url,
        timeout=timeout,
    )
    prepare_dataset(input_path, output_dir, source=source, data_dir=data_dir)
