"""Mermaid diagram renderer component for Streamlit."""
from __future__ import annotations
import streamlit.components.v1 as components


def render_mermaid(diagram: str, height: int = 400) -> None:
    """Render a Mermaid diagram string in Streamlit via an HTML component."""
    if not diagram or not diagram.strip():
        return

    # Escape backticks and backslashes for embedding in JS template literal
    safe = diagram.replace("\\", "\\\\").replace("`", "\\`")

    html = (
        "<!DOCTYPE html><html><head>"
        "<script src=\"https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js\"></script>"
        "</head><body style=\"margin:0;background:transparent\">"
        "<div id=\"diagram\" class=\"mermaid\" style=\"font-family:system-ui\">"
        + diagram +
        "</div>"
        "<script>mermaid.initialize({startOnLoad:true,theme:'default',securityLevel:'loose'});</script>"
        "</body></html>"
    )
    components.html(html, height=height, scrolling=True)
