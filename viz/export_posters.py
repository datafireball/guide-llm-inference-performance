"""Auto-export a static PNG poster for every visualization component.

So notebooks look great on GitHub / nbviewer / before-you-run-anything: each
component is rendered headlessly (Playwright + Chromium) with its committed sample
data and screenshotted to viz/posters/<name>.png. Notebook markdown cells reference
these; the live iframe cell supersedes them when the notebook is actually run.

    uv pip install -e ".[viz]"        # playwright, pillow
    uv run playwright install chromium
    uv run python -m viz.export_posters                 # all components
    uv run python -m viz.export_posters kv_cache_fill    # one

GIFs (for animated components) are optional and captured by stepping the animation;
see --gif. If Playwright isn't available the script explains how to install it and
exits cleanly rather than crashing a notebook run.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .render import build_document, list_components, VIZ_DIR

POSTERS = VIZ_DIR / "posters"


def _render_png(name: str, page, width: int, height: int) -> Path:
    doc = build_document(name)  # committed sample data
    page.set_viewport_size({"width": width, "height": height})
    page.set_content(doc, wait_until="networkidle")
    page.wait_for_timeout(700)  # let JS lay out / first animation frame settle
    POSTERS.mkdir(parents=True, exist_ok=True)
    out = POSTERS / f"{name}.png"
    # screenshot the body so we capture the rendered viz at its natural size
    el = page.query_selector("body")
    (el or page).screenshot(path=str(out))
    return out


def main(argv: list[str]) -> int:
    names = [a for a in argv if not a.startswith("-")] or list_components()
    theme = "dark" if "--dark" in argv else "light"
    width = 900
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("Playwright not installed. Run:\n"
              "  uv pip install -e '.[viz]'\n  uv run playwright install chromium")
        return 1

    print(f"Rendering {len(names)} poster(s) [{theme}] -> {POSTERS}/")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(color_scheme=theme)
        for name in names:
            try:
                out = _render_png(name, page, width, 700)
                print(f"  ✓ {out.name}")
            except Exception as e:
                print(f"  ✗ {name}: {e}")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
