"""Text in front of the TTS model: normalise, check, and cut into streamable chunks.

The models were trained on undiacritized text with inline tags:
    <happy> أهلا وسهلا! <laugh> يسعدني أخدمك.
  - emotion tags (happy | sad | calm | angry) open the text, at most one
  - event tags (laugh, sigh, ...) sit where the sound happens
Every rule here raises TextError with a stable code, so the API can answer with the common error shape.

Streaming: the first chunk is only a few words (it decides time-to-first-audio), the rest is cut at sentence
ends, or at commas once a piece grows long. Each chunk is synthesised on its own, so the emotion tag is
repeated in front of every chunk, and <whispering> carries over to the chunks after it.
"""

import re
import unicodedata
from typing import List, Optional, Sequence

from speech_service.tts.numbers import verbalize

EMOTIONS = ("happy", "sad", "calm", "angry")
EVENTS = ("laugh", "sigh", "breath", "gasp", "crying", "cough", "whispering", "short-pause", "long-pause")

_HARAKAT = re.compile("[ً-ْٰـ]")          # diacritics + tatweel
_INVISIBLE = re.compile("[​-‏‪-‮⁦-⁩﻿]")
_DIGITS = re.compile("[0-9٠-٩۰-۹]")
_TAG = re.compile(r"<\s*([^<>]{1,40}?)\s*>")
_ENDS = ("." , "!", "?", "؟", "…")


class TextError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _tag_name(raw: str) -> str:
    return re.sub(r"[\s_]+", "-", raw.strip().lower())       # "<short pause>" -> "short-pause"


def _lines_to_sentences(t: str) -> str:
    """A line break ends a sentence: headings and list items without a full stop get one."""
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return " ".join(ln if i == len(lines) - 1 or ln.endswith(_ENDS + ("،", ",", ":")) else ln + "."
                    for i, ln in enumerate(lines))


def prepare(text: str, emotion: Optional[str] = None, max_chars: int = 2000,
            emotions: Sequence[str] = EMOTIONS, events: Sequence[str] = EVENTS, numbers: bool = True) -> str:
    """Clean text ready for chunking, or TextError. numbers=True reads digits as Arabic words (tts/numbers.py)."""
    if not isinstance(text, str) or not text.strip():
        raise TextError("empty_text", "text is empty")
    t = unicodedata.normalize("NFC", text)
    t = _INVISIBLE.sub("", _HARAKAT.sub("", t))
    if numbers and _DIGITS.search(t):
        t = verbalize(t)
    t = t.replace("؛", "،").replace(";", "،")
    t = _lines_to_sentences(t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([.!?؟،,:])", r"\1", t).strip()        # "لوسيل ." -> "لوسيل."
    if len(t) > max_chars:
        raise TextError("text_too_long", f"text is {len(t)} characters; the limit is {max_chars}")
    if _DIGITS.search(t):                                  # only when numbers=False (or a digit survived)
        raise TextError("digits_not_supported",
                        "write numbers as words (e.g. خمسة وعشرين); this request has number reading switched off")

    lead: Optional[str] = None

    def fix(m: "re.Match") -> str:
        name = _tag_name(m.group(1))
        if name in events or name in emotions:
            return f" <{name}> "
        raise TextError("bad_tag", f"unknown tag <{m.group(1).strip()}>; emotions: {', '.join(emotions)}; "
                                   f"events: {', '.join(events)}")

    t = re.sub(r"\s+", " ", _TAG.sub(fix, t)).strip()
    if re.search(r"[<>]", re.sub(r"<[a-z-]+>", "", t)):
        raise TextError("bad_tag", "unbalanced '<' or '>' in the text")
    found = [n for n in re.findall(r"<([a-z-]+)>", t) if n in emotions]
    if found:
        m = re.match(r"^<([a-z-]+)>\s*", t)
        if len(found) > 1 or not m or m.group(1) not in emotions:
            raise TextError("bad_tag", "an emotion tag may appear once, at the very start of the text")
        lead, t = m.group(1), t[m.end():]
    if emotion:
        if emotion not in emotions:
            raise TextError("bad_emotion", f"emotion must be one of {', '.join(emotions)}")
        if lead and lead != emotion:
            raise TextError("bad_emotion", f"the text starts with <{lead}> but emotion={emotion!r} was also given")
        lead = emotion
    if not re.search(r"[^\W\d_]", re.sub(r"<[a-z-]+>", "", t)):
        raise TextError("empty_text", "text has no words, only tags or punctuation")
    return (f"<{lead}> " if lead else "") + t


def _words(tokens: List[str]) -> int:
    return sum(1 for x in tokens if not re.fullmatch(r"<[a-z-]+>", x))


def split_chunks(text: str, first_words: int = 3, max_words: int = 30, comma_words: int = 16,
                 min_words: int = 10) -> List[str]:
    """Cut prepared text into chunks for streaming. Emotion repeated per chunk; <whispering> carried over.

    Every chunk is synthesised on its own, and very short ones ("خمسة، اللؤلؤة.") let the voice drift (a male
    voice turning female for a moment), so after the first chunk a sentence end only closes a chunk once it has
    min_words words; short sentences are joined to the next."""
    lead = ""
    m = re.match(r"^(<(?:%s)>)\s*" % "|".join(EMOTIONS), text)
    if m:
        lead, text = m.group(1) + " ", text[m.end():]
    toks = text.split()
    groups: List[List[str]] = []
    i = 0
    if first_words > 0 and _words(toks) > first_words + 2:
        first, n = [], 0
        while i < len(toks) and n < first_words:
            first.append(toks[i]); n += not re.fullmatch(r"<[a-z-]+>", toks[i]); i += 1
        while i < len(toks) and re.fullmatch(r"<[a-z-]+>", toks[i]) and toks[i] != "<whispering>":
            first.append(toks[i]); i += 1
        if not first[-1].endswith(_ENDS + ("،", ",")):
            first[-1] = first[-1] + "،"                      # a soft pause, so the first chunk ends naturally
        groups.append(first)
    cur: List[str] = []
    for tok in toks[i:]:
        cur.append(tok)
        n = _words(cur)
        if (tok.endswith(_ENDS) and n >= min_words) or (tok.endswith(("،", ",")) and n >= comma_words) or n >= max_words:
            groups.append(cur); cur = []
    if cur:
        if groups and (_words(cur) < min_words // 2) and len(groups) > (1 if first_words > 0 else 0):
            groups[-1].extend(cur)                            # a short tail joins the chunk before it
        else:
            groups.append(cur)
    out, whisper = [], False
    for g in groups:
        body = " ".join(g)
        prefix = "<whispering> " if whisper and not body.startswith("<whispering>") else ""
        out.append(lead + prefix + body)
        whisper = whisper or "<whispering>" in g
    return out


def word_count(chunk: str) -> int:
    return _words(chunk.split())
