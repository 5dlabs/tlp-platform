"""Print-ready Letter HTML wrapper and optional WeasyPrint PDF export for TLP documents."""

from __future__ import annotations

from html import escape
import re

_BODY_RE = re.compile(r"<body[^>]*>(.*)</body>", re.IGNORECASE | re.DOTALL)

_PRINT_CSS = """
@page {
  size: letter;
  margin: 0.6in 0.65in;
}
* {
  box-sizing: border-box;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #1e242b;
  background: #f4f1ec;
  margin: 0;
  padding: 0;
  line-height: 1.5;
}
.tlp-print-toolbar {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.75rem 1.25rem;
  background: #1e242b;
  color: #ffffff;
  border-bottom: 3px solid #8b2e24;
}
.tlp-print-toolbar .tlp-toolbar-title {
  font-weight: 600;
  font-size: 0.95rem;
}
.tlp-print-toolbar .tlp-toolbar-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}
.tlp-print-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 40px;
  padding: 0.5rem 1rem;
  border-radius: 6px;
  border: 1px solid transparent;
  font-size: 0.9rem;
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
}
.tlp-print-btn-primary {
  background: #8b2e24;
  color: #ffffff;
}
.tlp-print-btn-secondary {
  background: transparent;
  color: #ffffff;
  border-color: rgba(255, 255, 255, 0.35);
}
.tlp-print-sheet {
  max-width: 8.5in;
  min-height: 10.2in;
  margin: 1.25rem auto;
  padding: 0.65in 0.7in;
  background: #ffffff;
  box-shadow: 0 2px 14px rgba(0, 0, 0, 0.08);
  border-radius: 4px;
}
.tlp-print-sheet header {
  border-bottom: 2px solid #8b2e24;
  padding-bottom: 0.75rem;
  margin-bottom: 1.25rem;
}
.tlp-print-sheet h1 {
  margin: 0 0 0.35rem 0;
  font-size: 1.4rem;
  color: #8b2e24;
}
.tlp-print-sheet h2 {
  margin: 1.1rem 0 0.4rem 0;
  font-size: 1rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #1e242b;
  border-bottom: 1px solid #e2ddd6;
  padding-bottom: 0.25rem;
}
.tlp-print-sheet table {
  width: 100%;
  border-collapse: collapse;
  margin: 0.75rem 0;
}
.tlp-print-sheet th,
.tlp-print-sheet td {
  border: 1px solid #d7d0c7;
  padding: 0.45rem 0.6rem;
  text-align: left;
}
.tlp-print-sheet th {
  background: #f7f5f2;
}
.tlp-print-sheet footer {
  margin-top: 2rem;
  padding-top: 0.65rem;
  border-top: 1px solid #d7d0c7;
  font-size: 0.85rem;
  color: #5c6670;
}
@media print {
  body {
    background: #ffffff;
  }
  .tlp-print-toolbar {
    display: none !important;
  }
  .tlp-print-sheet {
    margin: 0;
    padding: 0;
    max-width: none;
    min-height: auto;
    box-shadow: none;
    border-radius: 0;
  }
}
"""


def _extract_body_html(raw_html: str) -> str:
    match = _BODY_RE.search(raw_html)
    if match:
        return match.group(1).strip()
    return raw_html.strip()


def wrap_print_html(raw_html: str, title: str = "TLP Document") -> str:
    """Wrap raw document HTML with Letter @page print CSS and a print-hidden toolbar."""
    safe_title = escape(title.strip() or "TLP Document", quote=True)
    body_inner = _extract_body_html(raw_html)
    return (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8"/>'
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>'
        f"<title>{safe_title}</title>"
        f"<style>{_PRINT_CSS}</style>"
        "</head>"
        "<body>"
        '<div class="tlp-print-toolbar">'
        f'<span class="tlp-toolbar-title">{safe_title}</span>'
        '<div class="tlp-toolbar-actions">'
        '<a class="tlp-print-btn tlp-print-btn-secondary" href="/app/documents">Back to Documents</a>'
        '<button type="button" class="tlp-print-btn tlp-print-btn-primary" onclick="window.print()">'
        "Print / Save as PDF"
        "</button>"
        "</div>"
        "</div>"
        f'<main class="tlp-print-sheet">{body_inner}</main>'
        "</body>"
        "</html>"
    )


def render_pdf_bytes(raw_html: str) -> bytes | None:
    """Render HTML to PDF bytes using WeasyPrint if installed, otherwise return None cleanly."""
    try:
        import weasyprint  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        return bytes(weasyprint.HTML(string=raw_html).write_pdf())
    except OSError:
        return None


__all__ = ["render_pdf_bytes", "wrap_print_html"]
