"""Visualization library for the LLM inference-performance curriculum.

Self-contained HTML/JS educational visualizations, embedded in notebooks via
iframe-srcdoc (see render.py for why), driven by real benchmark data.

    import viz
    viz.show("kv_cache_fill", data=snapshot)     # inline interactive
    viz.standalone("qkv_attention", data=attn)   # browser-openable file
    viz.list_components()                         # what's available
"""

from .render import (
    Viz,
    show,
    standalone,
    build_document,
    save_data,
    list_components,
)

__all__ = ["Viz", "show", "standalone", "build_document", "save_data", "list_components"]
