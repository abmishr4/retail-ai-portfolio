"""What happens to the text a visitor types. The reply is always the site's own notice, which follows the settings, and never the model's words."""
from __future__ import annotations

import re

from retail_core import llm, questions

_POST = r"(?:job|role|position|vacancy) (?:posts?|postings?|descriptions?|ads?|adverts?|specs?)"
# What the visitor typed. "This site" and "this role" are not theirs, so a question about those is an ordinary one.
_OWN = (rf"(?:my (?:(?:pasted|typed|copied|submitted|uploaded|entered|last|previous|own|actual|raw|job) )?(?:text|messages?|questions?|answers?|chats?|conversations?|input|submission|prompts?|typing|paste|role|cv|resume|personal (?:data|info\w*|details)|{_POST})|(?:this|that|the|these|our) (?:text|messages?|chats?|conversations?|input|submission|paste|{_POST})"
        r"|my (?:data|info|information|details)(?! (?:warehouse|team|pipelines?|models?|platform|stack|sources?|quality|science))"
        r"|(?:what(?:ever)?|anything|everything|something|stuff|text|things?|the (?:\w+ )?\w+|a (?:\w+ ){0,2}(?:post|description|question|message)) (?:that )?I (?:\w+ )?(?:paste|type|submit|write|enter|share|send|upload|say|ask|put)\w*|what I (?:\w+ )?(?:wrote|sent|said))")
_KEPT = r"(?:sav(?:e[ds]?|ing)|hold(?:s|ing)?|held|hang(?:s|ing)? on to|stor(?:e[ds]?|ing|age)|keep(?:s|ing)?|kept|retain\w*|retention|log(?:s|ged|ging)?|record(?:s|ed|ing)?|shar(?:e[ds]?|ing)|delet\w+|eras\w+|track\w*|collect\w*|sell|sold|private|confidential\w*|anonymous|secure|safe|privacy)"
_KEEP = rf"(?:{_KEPT}|see|sees|seen|read|access\w*|sent|send|process(?:ed|es)?|train(?:ed|ing)?)"
_AUX = r"\b(?:do|does|is|are|will|would|can|could|who|how long|did|have|has|am|should|if|whether)\b.*?\b"
_OTHERS = r"\b(?:who(?: else)?|google|gemini|openai|third part(?:y|ies)|(?:outside|external|other|third[- ]party) (?:\w+ ){0,2}(?:providers?|compan(?:y|ies)|vendors?|services?|models?|ais?)|anyone(?: else)?|any ?body(?: else)?|others|a human|a person|people|someone)\b"
_NEAR = r"(?:\W+[\w'\u2019]+){0,4}?\W+"
# A question about the visitor's own words, or about this chat's privacy. Work questions such as "how do you store sales data?" are not.
ASKS = re.compile(rf"\bwhat (?:\w+ )?(?:happens?|do you do|will you do|is done|becomes?|goes on|will happen)\b.*\b{_OWN}"
                  rf"|\bwhere (?:does|do|is|are|will)\b.*\b{_OWN}\b.*\b(?:go|goes|stored|saved|kept|sent|end up)\b"
                  rf"|{_AUX}{_KEPT}{_NEAR}{_OWN}|{_AUX}{_OWN}{_NEAR}(?:{_KEPT}|sent|visible|public|processed|used (?:to|for)|seen|read by|passed)\b"
                  rf"|{_OTHERS}{_NEAR}(?:see|sees|reads?|access|gets?|view|process(?:es)?|receives?|look at){_NEAR}{_OWN}|\b(?:do|will|can) you (?:\w+ )?(?:read|see|review) (?:my|these|this|the) (?:chats?|messages?|conversations?)\b"
                  rf"|\b(?:do|does|is|are|will|can|if|whether) (?:this|the) (?:chat|conversation|site|website|page|form|box|bot|ai)\W+(?:\w+ ){{0,2}}?{_KEPT}\b"
                  r"|\b(?:privacy (?:policy|notice|statement)|your privacy|privacy of (?:this|the|my)|(?:data|chat) retention)\b.*\?|\b(?:what|how|tell me|explain)\b.*\b(?:your|the|this chat['\u2019]s) (?:privacy|retention)\b"
                  r"|\b(?:is|are) (?:this|it|these|that) (?:\w+ ){0,2}(?:private|confidential|anonymous|recorded|logged|saved|stored|being (?:saved|stored|recorded|logged))\b"
                  r"|\bare you (?:\w+ )?(?:saving|storing|logging|recording|keeping|tracking) (?:this|me|us|chats?|it)\b|\b(?:safe|ok|okay|fine|secure) (?:for (?:me|us) )?to (?:paste|type|share|submit|enter|upload|send|put)\b"
                  r"|\b(?:do|will|did) you (?:\w+ )?(?:save|store|log|record|retain|keep) (?:it|this|that|these|them|chats?|conversations?|messages?)(?= *(?:[?.!,]|$|for|after|somewhere|anywhere|when|once|on))", re.I)
_ASKING = re.compile(r"\?|^\W*(?:(?:and|also|so|but|please|plus|then|first)\W+)*(?:what|where|how|who|is|are|do|does|did|will|can|could|tell|explain|say|let me know)\b|[,:;]\s*(?:what|where|how|who|is|are|do|does|will|can)\b|\b(?:know|wonder(?:ing)?|ask|sure|tell me)\b", re.I)   # a line of a job post is not asking
# "How would you store our sales data?" is about work, and so is a line of a job post.
WORK = re.compile(r"\bhow (?:would|did|do) you (?:\w+ )?(?:store|process|collect|log|track|secure)\b(?! (?:this chat|my (?:text|message|question|chat)))|\b(?:customers?|sales|inventory|patients?|employees?|clients?|suppliers?|orders?)['\u2019]? (?:data|information|records)\b", re.I)
# The least a question about their text must mention before the model's reading of it is believed.
MAYBE = re.compile(r"\b(?:text|past(?:e|ed|ing)|typ(?:e|ed|ing)|messages?|chats?|conversations?|questions?|input|box|enter(?:ed|ing)?|submi\w+|words?|sa(?:y|id|ve[ds]?)|wrote|writ(?:e|ten|ing)|this|that|it|these|privacy|private|data|info\w*|details|stor(?:e[ds]?|age)|kept|keep)\b", re.I)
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
    return len(part) < 400 and bool(_ASKING.search(part) and ASKS.search(part)) and not WORK.search(part)


def parts(question: str) -> list[str]:
    """The separate requests in a message."""
    return [p.strip() for p in _PART.split(question) if p and _REQUEST.search(p)]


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
