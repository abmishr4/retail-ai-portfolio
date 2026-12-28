"""Contact details a visitor types: kept from the model, out of the logs and never repeated back."""
from __future__ import annotations

import re
from pathlib import Path

PRIVATE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?://)?(?:\w+\.)?linkedin\.com/\S+", re.I)


def masked(text: str) -> str:
    """Emails and LinkedIn links, whoever they belong to, become [removed]."""
    return PRIVATE.sub("[removed]", text)


def where(error: BaseException) -> str:
    """The file and line an error came from: enough to find it, without its message."""
    step = error.__traceback__
    while step and step.tb_next:
        step = step.tb_next
    return f"{Path(step.tb_frame.f_code.co_filename).name}:{step.tb_lineno}" if step else "unknown"
