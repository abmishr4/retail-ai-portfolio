"""Two things a browser can carry, each set only on request.

/remember-browser: a visitor's choice to be recognized across visits, made on the About the data page.
/test-device: a private page that labels my own phone and computer, so my tests stay out of the chats I review. It
exists only when TEST_DEVICE_CODE is set, and nothing on the site links to it.
"""
from __future__ import annotations

from html import escape
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from retail_core import questions

router = APIRouter(include_in_schema=False)


def _ours(request: Request) -> bool:
    """Another website must not be able to make this choice for a visitor."""
    return urlsplit(request.headers.get("origin", "")).netloc == request.headers.get("host")


@router.post("/remember-browser")
async def remember(request: Request):
    choice = parse_qs((await request.body()).decode("utf-8", "replace")).get("remember", [""])[0]
    if choice not in ("yes", "no") or not _ours(request) or (choice == "yes" and not questions.enabled()):
        raise HTTPException(400, "Please use the button on the About the data page.")
    response = RedirectResponse("/about-data/#chats", 303)
    questions.remember(response, request, choice == "yes")
    return response


def _page(is_test: bool, said: str = "", status: int = 200) -> HTMLResponse:
    form = ('<button class="btn" name="remove" value="1">Remove the label</button>' if is_test else
            '<p><label for="code">Code</label><br><input id="code" name="code" type="password" autocomplete="off" required></p><button class="btn">Label this browser</button>')
    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex">
<title>Test device</title><link rel="stylesheet" href="/static/css/theme.css"></head>
<body><main class="wrap" style="padding-block:48px"><h1>Test device</h1>
<p>{'This browser is a <b>test device</b>. Its chats are marked as tests.' if is_test else 'This browser counts as a <b>visitor</b>.'}</p>
{f'<p role="status">{escape(said)}</p>' if said else ''}<form method="post" action="/test-device">{form}</form></main></body></html>""",
                        status, headers={"Cache-Control": "no-store", "X-Robots-Tag": "noindex"})


@router.get("/test-device")
def show(request: Request):
    if not questions.can_label():
        raise HTTPException(404)
    return _page(questions.is_test(request))


@router.post("/test-device")
async def change(request: Request):
    if not questions.can_label():
        raise HTTPException(404)
    if not _ours(request):
        raise HTTPException(400, "Please use the button on the test device page.")
    form = parse_qs((await request.body()).decode("utf-8", "replace"))
    on = "remove" not in form
    if on and not questions.right_code(form.get("code", [""])[0]):
        return _page(questions.is_test(request), "That code is not right.", 403)
    response = _page(on)
    questions.label_device(response, request, on)
    return response
