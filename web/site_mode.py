"""Whether this deployment shows contact details. The one place that decides it.

PORTFOLIO_MODE=personal shows the email and LinkedIn address held in PORTFOLIO_EMAIL and PORTFOLIO_LINKEDIN.
PORTFOLIO_MODE=upwork, or anything else, shows neither and sends people to Upwork. The addresses are settings,
never code, so a deployment that isn't given them has nothing to leak.

Pages carry markers. The server fills them in before a page leaves, so nothing is hidden in the browser.
"""
from __future__ import annotations

import hashlib
import os
import re
from html import escape
from pathlib import Path

from starlette.datastructures import Headers
from starlette.responses import HTMLResponse, Response
from starlette.staticfiles import NotModifiedResponse, StaticFiles

from retail_core import llm, questions

ASK = "Interested in applying this to your business?"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LINKEDIN = re.compile(r"https://(?:www\.)?linkedin\.com/in/[\w-]+/?")


def mode() -> str:
    return "personal" if os.getenv("PORTFOLIO_MODE", "").strip().lower() == "personal" else "upwork"


def unlisted() -> bool:
    """Only a site set to upwork on purpose asks search engines to skip it, so a missing setting can't delist the main one."""
    return os.getenv("PORTFOLIO_MODE", "").strip().lower() == "upwork"


def contacts() -> list[dict]:
    """The links to show: none unless the mode is personal and the addresses are well formed."""
    if mode() != "personal":
        return []
    email, linkedin = os.getenv("PORTFOLIO_EMAIL", "").strip(), os.getenv("PORTFOLIO_LINKEDIN", "").strip()
    return ([{"label": "Email", "text": email, "href": f"mailto:{email}"}] if EMAIL.fullmatch(email) else []) + (
        [{"label": "LinkedIn", "text": "LinkedIn", "href": linkedin}] if LINKEDIN.fullmatch(linkedin) else [])


def chat_reply() -> str | None:
    """What the chat says when asked for contact details. None means the approved Upwork answer."""
    ways = {"Email": "email me at {}", "LinkedIn": "message me on {}"}
    said = " or ".join(ways[c["label"]].format(c["text"]) for c in contacts())
    return f"{said[0].upper()}{said[1:]}. Rates, timing and my current role are best settled there. Ask me anything about the work here." if said else None


ICONS = {"Email": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3.5 7 8.5 6 8.5-6"/>',
         "LinkedIn": '<path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-4 0v7h-4v-7a6 6 0 0 1 6-6z"/><rect x="2" y="9" width="4" height="12"/><circle cx="4" cy="4" r="2"/>'}
SAY = {"Email": "Email me", "LinkedIn": "Connect on LinkedIn"}
ON_UPWORK = f"<p>{ASK} Message me on Upwork.</p>"


def _links(css: dict | str, text=lambda c: SAY[c["label"]]) -> str:
    """One link per contact, each with its icon. Without text, the name goes to screen readers and the tooltip."""
    out = []
    for c in contacts():
        name, said = SAY[c["label"]], text(c)
        out.append(f'<a class="{css if isinstance(css, str) else css[c["label"]]}" href="{escape(c["href"])}"'
                   + ("" if c["label"] == "Email" else ' target="_blank" rel="noopener"')
                   + (">" if said else f' title="{name}" aria-label="{name}">')
                   + f'<svg class="reach-ic" viewBox="0 0 24 24" aria-hidden="true">{ICONS[c["label"]]}</svg>{escape(said)}</a>')
    return "".join(out)


# Every place that depends on the mode: marker in the page -> (what the personal site shows, what the Upwork site shows).
# To add one, put <!--contact:NAME--> in a page and a line here. To change a rule, change its line.
PLACES = {
    "nav": (lambda: _links("icon-btn reach-nav", lambda c: ""), ""),                       # top bar, every page
    "home": (lambda: f'<p class="reach phone">{_links("plain")}</p>', ""),                 # home page, phones only: the top bar has no room there
    "about": (lambda: f'<div class="reach stack">{_links({"Email": "btn", "LinkedIn": "btn ghost"}, lambda c: c["text"] if c["label"] == "Email" else SAY["LinkedIn"])}</div>', ""),   # work page, beside the photo
    "about-note": (lambda: "", ON_UPWORK),                                                # work page, About text
    "close": (lambda: f'<p>{ASK}</p><p class="reach">{_links({"Email": "btn", "LinkedIn": "btn ghost"})}</p>', ON_UPWORK),   # end of each project page
}


def render(path: str | Path, remembered: bool = False) -> str:
    html, shown = Path(path).read_text(encoding="utf-8"), bool(contacts())
    return re.sub(r"<!--contact:([\w-]+)-->", lambda m: PLACES[m[1]][0]() if shown else PLACES[m[1]][1], html).replace("<!--chat-notice-->", escape(questions.notice(llm.available()))).replace("<!--chat-kept-->", questions.kept(llm.available())).replace("<!--chat-state-->", "Live AI" if llm.available() else "Saved").replace("<!--chat-more-->", questions.more()).replace("<!--chat-privacy-->", questions.privacy(llm.available(), remembered))


def page(path: str | Path, remembered: bool = False) -> HTMLResponse:
    return HTMLResponse(render(path, remembered))


class Pages(StaticFiles):
    """Static files, with every HTML page rendered for this deployment."""

    def file_response(self, full_path, stat_result, scope, status_code: int = 200) -> Response:
        if not str(full_path).endswith(".html"):
            return super().file_response(full_path, stat_result, scope, status_code)
        body = render(full_path)   # tagged by content, so changing the mode never leaves an old page in a browser
        response = HTMLResponse(body, status_code, headers={"etag": f'"{hashlib.sha256(body.encode()).hexdigest()[:32]}"'})
        return NotModifiedResponse(response.headers) if self.is_not_modified(response.headers, Headers(scope=scope)) else response
