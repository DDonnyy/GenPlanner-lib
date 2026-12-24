"""Files and tags that help search engines and AI assistants find the right page and the current names.

For every page: ``<title>``, description and Open Graph tags, taken from its ``.. meta::`` directive (``:title:`` and
``:description:``). For the site: ``sitemap.xml``, ``llms.txt`` (tasks and names, https://llmstxt.org) and
``llms-full.txt`` (all pages, signatures and docstrings).
"""

import inspect
import json
import re
from html import escape, unescape
from pathlib import Path

from docutils import nodes
from sphinx.util import logging

import genplanner

logger = logging.getLogger(__name__)

SITE = "https://ddonnyy.github.io/GenPlanner-lib/"
SOURCE = "https://github.com/DDonnyy/GenPlanner-lib"
IMAGE = f"{SITE}_static/logo_full.png"


def page_url(pagename: str) -> str:
    return SITE if pagename == "index" else f"{SITE}{pagename}.html"


def describe(doctree) -> dict:
    return {node["name"]: node["content"] for node in doctree.findall(nodes.meta) if "name" in node}


def software(description: str) -> str:
    """schema.org description of the library for the main page."""
    data = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "GenPlanner",
        "description": description,
        "url": SITE,
        "codeRepository": SOURCE,
        "programmingLanguage": "Python",
        "license": f"{SOURCE}/blob/main/LICENSE",
        "version": genplanner.__version__,
        "sameAs": ["https://pypi.org/project/genplanner/"],
    }
    return f'<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>'


def add_tags(_app, pagename, _templatename, context, doctree):
    if doctree is None:  # search, index and source pages
        return
    meta = describe(doctree)
    title = meta.get("title") or unescape(re.sub("<[^>]+>", "", context.get("title", "")))
    description = meta.get("description", "")
    if not description and not pagename.startswith("generated/"):
        logger.warning("page %s has no description in a meta directive", pagename)
    context["search_title"] = title if "GenPlanner" in title else f"{title} - GenPlanner"  # _templates/page.html
    properties = {
        "og:type": "website",
        "og:site_name": "GenPlanner",
        "og:title": title,
        "og:description": description,
        "og:url": page_url(pagename),
        "og:image": IMAGE,
    }
    tags = [f'<meta property="{name}" content="{escape(value)}">' for name, value in properties.items() if value]
    if pagename == "index":
        tags.append(software(description))
    context["metatags"] = context.get("metatags", "") + "\n" + "\n".join(tags) + "\n"


def write_sitemap(out: Path, pages: list[str]) -> None:
    entries = "\n".join(f"  <url><loc>{page_url(page)}</loc></url>" for page in pages)
    text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{entries}\n</urlset>\n'
    )
    (out / "sitemap.xml").write_text(text, encoding="utf-8")


def api_text(name: str) -> str:
    """Signature and docstring of a public class, and the first lines of its methods, as Markdown."""
    value = getattr(genplanner, name)
    parts = [f"#### {name}\n\n```python\n{name}{inspect.signature(value)}\n```\n\n{inspect.getdoc(value) or ''}"]
    for member, item in vars(value).items():
        if not member.startswith("_") and (inspect.isfunction(item) or isinstance(item, (property, classmethod))):
            line = (inspect.getdoc(getattr(value, member)) or "").split("\n\n")[0]
            parts.append(f"- `{name}.{member}`: {' '.join(line.split())}")
    return "\n".join(parts)


def write_llms(app, out: Path, pages: list[str]) -> None:
    source = Path(app.srcdir)
    intro = (source / "llms.md").read_text(encoding="utf-8")
    named = re.findall(r"`(\w+)`", intro.split("## Tasks and names")[1].split("\n## ")[0])
    for name in named:
        if not hasattr(genplanner, name) and not hasattr(genplanner.GenPlanner, name):
            logger.warning("llms.md names %s, which GenPlanner does not have", name)

    written = [page for page in pages if not page.startswith("generated/")]
    listing = "\n".join(
        f"- [{app.env.titles[page].astext()}]({page_url(page)}): "
        f"{describe(app.env.get_doctree(page)).get('description', '')}"
        for page in written
        if page != "index"
    )
    text = intro.replace("{version}", genplanner.__version__).replace("{pages}", listing)
    (out / "llms.txt").write_text(text, encoding="utf-8")

    full = [text]
    for page in written:
        if page != "index":
            body = (source / f"{page}.rst").read_text(encoding="utf-8")
            body = re.sub(r"^\.\. (?:meta|autosummary)::.*\n(?:[ \t]+.*\n|\n(?=[ \t]))*", "", body, flags=re.M)
            full.append(f"<!-- {page_url(page)} -->\n\n{body.strip()}\n")
    full += [api_text(name) for name in dict.fromkeys(named) if inspect.isclass(getattr(genplanner, name, None))]
    (out / "llms-full.txt").write_text("\n\n".join(full), encoding="utf-8")


def write_files(app, exception):
    if exception or app.builder.name != "html":
        return
    pages = sorted(app.env.found_docs, key=lambda page: (page != "index", page))
    write_sitemap(Path(app.outdir), pages)
    write_llms(app, Path(app.outdir), pages)


def setup(app):
    app.connect("html-page-context", add_tags)
    app.connect("build-finished", write_files)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
