# Build and view the documentation

Install the documentation dependencies:

```bash
uv sync --extra docs
```

Preview the documentation locally:

```bash
uv run zensical serve
```

Build the static site and treat warnings as errors:

```bash
uv run zensical build --strict
```

The local preview is available at <http://127.0.0.1:8000/> by default. The
static site is written to `site/`.
