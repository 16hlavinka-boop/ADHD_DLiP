"""The HTML pieces that the report is made of."""

import base64
import json
import os
import struct
from html import escape
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
import vl_convert
from IPython.display import HTML, display
from plotly.offline import get_plotlyjs, get_plotlyjs_version

from adhd_dlip.services.experiments import (
    reports,
)

RESIZE = "window.dispatchEvent(new Event('resize'))"
"""Charts measure their width too early next to other content or in closed sections."""

_STYLE = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
_IN_COLAB = "COLAB_NOTEBOOK_ID" in os.environ


def page(content: str) -> str:
    """Content in the report's style."""
    return f'<style>{_STYLE}</style><div class="adhd">{content}</div>'


def show(content: str) -> None:
    libraries = _online_libraries() if _IN_COLAB else ""
    display(HTML(libraries + page(content)))  # type: ignore[no-untyped-call]


def setup() -> None:
    """Embed the chart libraries once for all outputs."""
    # Every training process would print TensorFlow's start-up notes in the notebook.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    if _IN_COLAB:
        return
    vega = vl_convert.javascript_bundle()  # type: ignore[call-arg]
    # Hiding "define" stops a module loader, as on Kaggle, from taking the libraries.
    scripts = "".join(
        f"<script>(function(define) {{{code}}}).call(window);</script>"
        for code in (get_plotlyjs(), vega)
    )
    display(HTML(scripts))  # type: ignore[no-untyped-call]


def _online_libraries() -> str:
    """Colab shows every output in its own frame, so each one loads the libraries."""
    packages = {
        "vega": vl_convert.get_vega_version(),
        "vega-lite": vl_convert.get_vegalite_versions()[-1],
        "vega-embed": vl_convert.get_vega_embed_version(),
    }
    urls = [f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"] + [
        f"https://cdn.jsdelivr.net/npm/{name}@{version}"
        for name, version in packages.items()
    ]
    return "".join(f'<script src="{url}"></script>' for url in urls)


def _script(value: Any) -> str:
    return json.dumps(value, allow_nan=False).replace("</", "<\\/")


def vega(spec: dict[str, Any], rows: pd.DataFrame) -> str:
    rows = rows.astype(object).where(rows.notna(), None)
    spec = {"width": "container", **reports.with_data(spec, rows)}
    name = f"chart-{uuid4().hex[:10]}"
    return (
        f'<div id="{name}" class="chart"></div><script>vegaEmbed("#{name}", '
        f"{_script(spec)}, {{actions: false}}).then(() => "
        f'document.getElementById("{name}").clientWidth && {RESIZE});</script>'
    )


def plotly(figure: go.Figure) -> str:
    html: str = figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displaylogo": False, "responsive": True},
    )
    return html


def image(spec: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Draw a chart as a picture, which can be replaced without flickering."""
    png = vl_convert.vegalite_to_png(
        reports.with_data({**spec, "width": 900}, pd.DataFrame(rows)), scale=2
    )
    width, height = struct.unpack(">II", png[16:24])
    return (
        f'<img width="{width // 2}" height="{height // 2}" decoding="sync" '
        f'src="data:image/png;base64,{base64.b64encode(png).decode()}">'
    )


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return (
        f"{value:.4g}"
        if isinstance(value, float)
        else (escape(str(value)).replace("\n", "<br>"))
    )


def table(
    table: pd.DataFrame,
    formats: dict[str, str] | None = None,
    *,
    index: bool = False,
    wrap: bool = False,
) -> str:
    """Scrollable table; ``formats`` overrides the compact number format."""
    cells = {
        column: [
            (formats or {})[column].format(value)
            if column in (formats or {}) and pd.notna(value)
            else _cell(value)
            for value in table[column].astype(object)
        ]
        for column in table
    }
    html = pd.DataFrame(cells, index=table.index).to_html(
        index=index, escape=False, border=0
    )
    return f'<div class="scroll{" wrap" if wrap else ""}">{html}</div>'


def bar(text: str, share: float) -> str:
    return (
        f'<div>{escape(text)}</div><div class="bar">'
        f'<div style="width:{share:.1%};background:{reports.chart_colors()[1]}"></div>'
        "</div>"
    )


def caption(text: str) -> str:
    return f'<div class="caption">{text}</div>'


def heading(text: str) -> str:
    return f"<h3>{escape(text)}</h3>"


def note(text: str) -> str:
    return f'<div class="note">{escape(text)}</div>'


def section(title: str, *content: str) -> str:
    """Closed until it is clicked; charts inside get their width when it opens."""
    return (
        f'<details ontoggle="{RESIZE}">'
        f"<summary>{title}</summary>{''.join(content)}</details>"
    )


def columns(left: str, right: str, style: str = "") -> str:
    return f'<div class="columns {style}"><div>{left}</div><div>{right}</div></div>'


def link(text: str, url: str) -> str:
    if not url:
        return escape(text)
    return f'<a href="{escape(url)}" target="_blank" rel="noopener">{escape(text)}</a>'
