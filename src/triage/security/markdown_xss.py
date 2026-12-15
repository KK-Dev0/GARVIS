"""C3 XSS Defense: Server-side Markdown rendering (markdown-it-py) + strict nh3 sanitization."""

from __future__ import annotations

import nh3
from markdown_it import MarkdownIt

ALLOWED_HTML_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "br",
        "strong",
        "em",
        "code",
        "pre",
        "blockquote",
        "ul",
        "ol",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "a",
        "table",
        "thead",
        "tbody",
        "tr",
        "th",
        "td",
        "del",
        "span",
    }
)

ALLOWED_HTML_ATTRIBUTES: dict[str, set[str]] = {
    "a": {"href", "title"},
    "code": {"class"},
    "th": {"align"},
    "td": {"align"},
}

ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https", "mailto"})

# Layer 1: Disable raw HTML parsing in CommonMark (`html=False`) so untrusted
# HTML blocks cannot hijack Markdown block structure or inject raw DOM elements.
# Layer 2: Run nh3.clean with strict tag/attribute/URL-scheme allowlists on the
# rendered HTML output for defense-in-depth.
_MD_PARSER = (
    MarkdownIt("commonmark", {"html": False, "linkify": False, "typographer": False})
    .enable("table")
    .enable("strikethrough")
)


def sanitize_html_fragment(raw_html: str) -> str:
    """Clean an arbitrary HTML string with nh3 using our strict tag/attribute/scheme policy."""
    return nh3.clean(
        raw_html,
        tags=set(ALLOWED_HTML_TAGS),
        clean_content_tags={"script", "style", "iframe", "svg", "math", "noscript"},
        attributes={tag: set(attrs) for tag, attrs in ALLOWED_HTML_ATTRIBUTES.items()},
        url_schemes=set(ALLOWED_URL_SCHEMES),
        link_rel="noopener noreferrer nofollow",
        strip_comments=True,
    )


def render_safe_markdown(markdown_text: str) -> str:
    """Render untrusted GitHub issue Markdown into strictly XSS-safe HTML."""
    rendered_html = _MD_PARSER.render(markdown_text)
    return sanitize_html_fragment(rendered_html)
