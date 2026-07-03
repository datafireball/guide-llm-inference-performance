"""Render self-contained HTML/JS visualizations inside notebooks — reliably.

Why iframe-srcdoc: JupyterLab sanitizes bare <script> in cell output, so
`display(HTML(...))` with inline JS silently does nothing there. Wrapping the whole
self-contained document in an <iframe srcdoc="..."> runs the JS in a sandboxed
child document that behaves identically in JupyterLab, classic Notebook, VS Code,
and nbconvert→HTML. That is the entire trick, and it's what makes these work.

A "component" is a fragment file at viz/components/<name>.html containing markup +
a <style> + a <script> that reads `window.VIZ_DATA`. render assembles it into a full
document (theme.css injected once, real data injected as JSON) and hands it back.

Usage in a notebook
-------------------
    import viz
    viz.show("kv_cache_fill", data=kv_snapshot)      # -> interactive iframe, inline
    viz.standalone("qkv_attention", data=attn, out="viz/out/qkv.html")   # browser file

`data` is any JSON-serializable object; the component reads it as `window.VIZ_DATA`.
If omitted, render falls back to viz/data/<name>.json (the committed sample), so a
component renders even before you run anything.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Optional

VIZ_DIR = Path(__file__).resolve().parent
COMPONENTS = VIZ_DIR / "components"
DATA_DIR = VIZ_DIR / "data"
THEME_CSS = VIZ_DIR / "theme.css"

# per-component default iframe heights (px); override via show(height=...)
_DEFAULT_HEIGHTS = {
    "qkv_attention": 640,
    "kv_cache_fill": 560,
    "roofline": 560,
    "prefill_decode": 420,
    "autoregressive_recompute": 500,
    "kernel_timeline": 460,
    "flash_tiling": 600,
    "bitwidth": 560,
    "head_sharing": 600,
    "continuous_batching": 520,
    "paged_attention": 600,
    "spec_decode": 560,
    "parallelism": 560,
    "test_time_scaling": 560,
    "progression_dashboard": 620,
}


class Viz:
    """Holds a full self-contained HTML document; renders as an inline iframe."""

    def __init__(self, document: str, height: int = 540):
        self.document = document
        self.height = height

    def _iframe(self) -> str:
        # srcdoc content is HTML-attribute-escaped so the whole doc rides inside one attr.
        escaped = html.escape(self.document, quote=True)
        return (
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:{self.height}px;border:0;'
            f'border-radius:10px;overflow:hidden;color-scheme:light dark;" '
            f'sandbox="allow-scripts allow-popups" loading="lazy"></iframe>'
        )

    def _repr_html_(self) -> str:  # Jupyter/VS Code call this
        return self._iframe()

    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.document, encoding="utf-8")
        return out


def _load_component(name: str) -> str:
    path = COMPONENTS / f"{name}.html"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in COMPONENTS.glob("*.html"))) or "(none yet)"
        raise FileNotFoundError(f"No component '{name}'. Available: {available}")
    return path.read_text(encoding="utf-8")


def _load_default_data(name: str) -> Any:
    path = DATA_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def build_document(name: str, data: Optional[Any] = None, theme: Optional[str] = None) -> str:
    """Assemble the full self-contained HTML document for a component."""
    fragment = _load_component(name)
    css = THEME_CSS.read_text(encoding="utf-8") if THEME_CSS.exists() else ""
    if data is None:
        data = _load_default_data(name)
    # Guard the JSON against breaking out of the <script> element.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    theme_attr = f' data-theme="{theme}"' if theme in ("light", "dark") else ""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<style>{css}</style></head>"
        f"<body class='viz-root'{theme_attr}>"
        f"<script>window.VIZ_DATA = {payload};</script>"
        f"{fragment}"
        "</body></html>"
    )


def show(name: str, data: Optional[Any] = None, height: Optional[int] = None,
         theme: Optional[str] = None) -> Viz:
    """Return an inline-rendering Viz for `name`, injected with `data`."""
    doc = build_document(name, data=data, theme=theme)
    h = height or _DEFAULT_HEIGHTS.get(name, 540)
    return Viz(doc, height=h)


def standalone(name: str, data: Optional[Any] = None, out: str | Path = None,
               theme: Optional[str] = None) -> Path:
    """Write a browser-openable self-contained .html for `name`."""
    doc = build_document(name, data=data, theme=theme)
    out = Path(out) if out else (VIZ_DIR / "out" / f"{name}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


def save_data(name: str, data: Any) -> Path:
    """Persist a real-run data snapshot to viz/data/<name>.json (feeds viz + posters)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return path


def list_components() -> list[str]:
    return sorted(p.stem for p in COMPONENTS.glob("*.html"))
