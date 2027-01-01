"""What happens to the text a visitor types. The reply is always the site's own notice, which follows the settings, and never the model's words."""
from __future__ import annotations

import re

from retail_core import llm, questions

_MINE = r"(?:(?:my|this|the|these|our) (?:text|messages?|questions?|answers?|chats?|conversations?|input|submission|prompts?|typing|paste|personal (?:data|info\w*|details)|(?:job|role) (?:posts?|descriptions?|ads?|specs?)|role|cv|resume)|my (?:data|info|information|details)(?! (?:warehouse|team|pipelines?|models?|platform|stack|sources?|quality|science))|(?:what(?:ever)?|anything|everything|something|stuff|text|things?|the \w+|a (?:\w+ ){0,2}(?:post|description)) (?:that )?I (?:\w+ )?(?:paste|type|submit|write|enter|share|send|upload|say|ask|put|pasted|typed|submitted|wrote|entered|shared|sent|said|asked)\w*|(?:this|the) (?:chat|conversation|site|website|page|form|box|bot|ai))"
_KEEP = r"(?:sav(?:e[ds]?|ing)|stor(?:e[ds]?|ing|age)|keep(?:s|ing)?|kept|retain\w*|retention|log(?:s|ged|ging)?|record(?:s|ed|ing)?|shar(?:e[ds]?|ing)|delet\w+|eras\w+|remov\w+|track\w*|collect\w*|sell|sold|private|confidential\w*|anonymous|secure|safe|visible|public|train(?:ed|ing)?|sent|send|process(?:ed|es|ing)?|see|sees|seen|read|access\w*|look at|privacy)"
# A question about the visitor's own words, or about this chat's privacy. Work questions such as "how do you store sales data?" are not.
ASKS = re.compile(rf"\bwhat (?:\w+ )?(?:happens?|do you do|will you do|is done|becomes?|goes on|will happen)\b.*\b{_MINE}"
                  rf"|\bwhere (?:does|do|is|are|will)\b.*\b{_MINE}\b.*\b(?:go|goes|stored|saved|kept|sent|end up)\b"
                  rf"|\b(?:do|does|is|are|will|would|can|could|who|how long|did|have|has|am|should)\b.*\b{_KEEP}\b.*\b{_MINE}|\b(?:do|does|is|are|will|can|could|who|how long|did|have|has|should)\b.*\b{_MINE}\b.*\b{_KEEP}\b"
                  r"|\b(?:privacy (?:policy|notice|statement)|your privacy|privacy of (?:this|the|my)|(?:data|chat) retention|gdpr)\b.*\?|\b(?:what|how|tell me|explain)\b.*\b(?:your|the|this chat['\u2019]s) (?:privacy|retention)\b"
                  r"|\b(?:google|gemini|openai|third part(?:y|ies)|anyone(?: else)?|any ?body|a human|a person|someone)\b.*\b(?:see|sees|read|reads|get|gets|process|processes|receive|receives)\b.*\b(?:this|my|what I)\b"
                  r"|\b(?:is|are) (?:this|it|these|that) (?:\w+ ){0,2}(?:private|confidential|anonymous|recorded|logged|saved|stored|being (?:saved|stored|recorded|logged))\b"
                  r"|\bare you (?:\w+ )?(?:saving|storing|logging|recording|keeping|tracking) (?:this|me|us|chats?|it)\b|\b(?:safe|ok|okay|fine|secure) (?:for (?:me|us) )?to (?:paste|type|share|submit|enter|upload|send|put)\b"
                  r"|\b(?:do|will|did) you (?:\w+ )?(?:save|store|log|record|retain|keep) (?:it|this|that|these|them|chats?|conversations?|messages?)(?= *(?:[?.!,]|$|for|after|somewhere|anywhere|when|once|on))", re.I)
# "How would you store our sales data?" is about work, and so is a line of a job post.
WORK = re.compile(r"\bhow (?:would|did|do) you (?:\w+ )?(?:store|process|collect|log|track|secure)\b(?! (?:this chat|my (?:text|message|question|chat)))|\b(?:customers?|sales|inventory|patients?|employees?|clients?|suppliers?|orders?)['\u2019]? (?:data|information|records)\b", re.I)
# Short questions that lean on the turn before, asked after a privacy answer or a pasted role.
LEANS = re.compile(rf"^\W*(?:(?:and|so|but|ok|okay|also|then)\W+)*(?:(?:for )?how long\W*$|how long (?:is|are|do|does|will)\b.*\b(?:it|that|this|them|they)\b|for \w+ days|why\W*$|(?:who|does|do|did|is|are|will|can|could)\b(?=.*\b{_KEEP}\b).*\b(?:it|that|this|them|they)\b|(?:what about )?(?:google|gemini|you)\W*$)", re.I)
_PART = re.compile(r"(?<=[.!?])\s+|\n+|(?:,|;)?\s+(?:and|but|plus|then|also)(?: also| then)?,?\s+(?=(?:please |can you |could you )?(?:tell|explain|say|let me know|what|where|how|who|do|does|is|are|will|can|assess|compare|review|check|give|show|summari[sz]e|evaluate)\b)|;\s+", re.I)
_REQUEST = re.compile(r"\?|\b(?:what|how|who|which|where|when|why)\b|^\W*(?:please |can you |could you |also )*(?:assess|compare|review|check|give|show|tell|explain|summari[sz]e|evaluate|describe|match|rate|read)\b", re.I)
# The model is not told how chats are kept, so whatever it says about that is a guess.
GUESS = re.compile(r"\b(?:your|the) (?:text|messages?|questions?|chats?|conversations?|input|submission|paste|(?:job|role) (?:posts?|descriptions?)|role|personal (?:data|information)|(?:data|information|details)(?= (?:is|are|stays?|will|you)))\b[^.!?\n]*\b(?:sav(?:e|ed|ing)|stor(?:ed|ing)|kept|retained|logged|recorded|shared|deleted|discarded|private|confidential|processed|stays?|remains?|sent to|used (?:to|for|only)|trained?)\b"
                   r"|\b(?:I|we|this (?:chat|site)|it|nothing|none)\b[^.!?\n]*\b(?:sav(?:e|es|ed)|stor(?:e|es|ed)|keeps?|kept|retains?|retained|logs?|logged|records?|recorded|shar(?:e|es|ed))\b[^.!?\n]*\b(?:your (?:text|messages?|questions?|chats?|conversations?|input|details|personal)|you (?:paste|type|submit|write|enter|share|send)|(?:this|the) (?:chat|conversation)|chats|conversations)\b"
                   r"|\b(?:nothing|none|anything|everything|whatever|what) (?:of what )?(?:that )?you (?:paste|type|submit|write|enter|share|send|say|ask)\b[^.!?\n]*\b(?:sav\w+|stor\w+|kept|logged|recorded|shared|private|deleted)\b|\b(?:this|the) (?:chat|conversation|site) is (?:\w+ )?(?:private|confidential|anonymous|secure)\b", re.I)


def reply() -> str:
    """The notice beside the chat, for the settings this copy of the site runs with."""
    told = questions.notice(llm.available())
    return told if questions.enabled() else "This site does not keep chats. " + (told or "Your text is not sent to an AI model.")


def link() -> dict:
    return {"label": "About the data", "href": "/about-data/#chats" if questions.enabled() else "/about-data/", "line": "What the chats keep, and for how long."}


def _asks(part: str) -> bool:
    return len(part) < 400 and bool(ASKS.search(part)) and not WORK.search(part)


def split(question: str, history: list[dict], job) -> tuple[bool, str]:
    """Whether they ask what happens to their text, and the rest of the message, if it asks for something else."""
    last = history[-1].get("question", "") if history else ""
    if last and len(question) < 90 and LEANS.search(question) and not WORK.search(question) and any(_asks(p) for p in _PART.split(last) if p):
        return True, ""
    if last and job(last) and len(question) < 90 and re.search(r"\b(?:sav|stor|keep|kept|retain|log|record|delet|private|confidential)\w*\b", question, re.I) and LEANS.search(question):
        return True, ""
    parts = [p.strip() for p in _PART.split(question) if p and p.strip()]
    rest = [p for p in parts if not _asks(p)]
    if len(rest) == len(parts):
        return False, question
    left = " ".join(rest).strip()
    return True, left if len(left) > 160 or any(_REQUEST.search(p) for p in rest) else ""


def honest(text: str) -> tuple[str, bool]:
    """The answer without the model's own guesses about what happens to the visitor's text, and whether there were any."""
    kept = [s for s in re.split(r"(?<=[.!?])(?=\s)|(?=\n)", text) if re.search(r"\bwould\b", s) or not GUESS.search(s)]
    out = re.sub(r"\n{3,}", "\n\n", "".join(kept)).strip()
    return (text, False) if len("".join(kept)) == len(text) else (out, True)
