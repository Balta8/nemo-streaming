"""Generate Arabic voice-agent text for TTS data (Python 3.10+, stdlib only).

Per row: OpenAI (strict JSON schema) -> validation (length bucket, dialect markers, English,
numbers, diversity) -> canonical spelling -> optional event tags -> two renderings:

  train_text   what our TTS trains on: clean canonical spelling, our tag format
               (emotion tag first, e.g. "<sad> ... <breath> ...").
  teacher_text what is sent to the teacher bot: lexicon pronunciation hints + its tag format
               (e.g. "<short pause>").

The audio the teacher returns for teacher_text is paired with train_text for training.
"""

import argparse
from collections import Counter
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
GENERATOR_VERSION = 3   # bump when the slot plan or row format changes; resumes refuse a different version
SCENARIOS = ("حجز", "توصيل", "عقار", "دعم التطبيق", "زيارة", "اتجاهات")
VARIETIES = ("msa", "qatari", "mixed")
DEFAULT_EMOTIONS = ("sad", "happy", "calm", "angry")
ENGLISH_STYLES = ("word", "ui_label", "short_phrase")
# described in Arabic to the model so the style name itself never leaks into the text
ENGLISH_STYLE_AR = {"word": "كلمة إنجليزية واحدة", "ui_label": "اسم زر أو صفحة بالإنجليزية",
                    "short_phrase": "عبارة إنجليزية قصيرة من كلمتين أو ثلاث"}
LEAKED = {"word", "ui_label", "label", "short_phrase", "phrase", "english", "slot"}
NO_PLACE_SCENARIOS = {"دعم التطبيق"}

# words = (min, max) total words, sentences = (min, max)
LENGTHS = {
    "short": {"words": (2, 8), "sentences": (1, 1)},
    "medium": {"words": (9, 28), "sentences": (1, 2)},
    "long": {"words": (35, 70), "sentences": (3, 5)},
}
LENGTH_CYCLE = ("short", "medium", "long", "medium", "short", "medium", "medium", "long", "short", "medium")

# our tag -> teacher bot tag (the bot's tag sheet: <short pause>/<long pause> are written with a space)
EVENT_TEACHER = {
    "breath": "<breath>", "short-pause": "<short pause>", "long-pause": "<long pause>",
    "sigh": "<sigh>", "laugh": "<laugh>", "crying": "<crying>", "gasp": "<gasp>",
    "cough": "<cough>", "whispering": "<whispering>",
}
# which event a row gets, by its emotion (weights). Every tag on the bot's sheet is covered.
# Rare sounds get more weight so each tag ends up with roughly 100+ examples in a 10 h set.
EVENT_WEIGHTS = {
    "sad": {"sigh": 2, "crying": 3, "breath": 1, "short-pause": 1, "long-pause": 1},
    "happy": {"laugh": 4, "gasp": 2, "breath": 1, "short-pause": 1, "long-pause": 1},
    "angry": {"sigh": 2, "breath": 2, "short-pause": 2, "long-pause": 2},
    "calm": {"whispering": 4, "breath": 2, "short-pause": 2, "long-pause": 1},
    None: {"cough": 4, "whispering": 2, "gasp": 2, "breath": 1.5, "short-pause": 1.5, "long-pause": 1.5},
}

# Qatari / Gulf markers. STRONG ones must never appear in MSA rows.
QA_STRONG = set("""تبي تبون تبين أبي ابي نبي يبي يبون الحين اللحين شلون وايد عشان علشان اللي باجر
جذي كذي وش ويش ابشر أبشر مب هني شوي يعطيك عساك خلني خلنا خلك دايم دايما
تشوف شوف نشوف يشوف شي احنا إحنا ويانا حبيت تجي يجي نجي خبرني عطني عطيني""".split())
QA_WEAK = set("زين ترى يالله ماعليه عقب".split())   # عقب is also MSA ("عقب الاجتماع")
# formal MSA words that should not appear in a Qatari row
MSA_ONLY = set("سوف لكي الذي التي الذين يمكنك يمكنكم نود تريد تريده تريدين لقد ليس".split())
# other dialects (Egyptian / Levantine) the cheaper models slip into; never valid here
NON_QATARI = set("مش مش ازاي إزاي دلوقتي دلوقت عايز عاوز هيك هلق بدي بدك منيح كتير ليه".split())
QA_WEAK_PREFIX = re.compile(r"^هال\w{2,}$")  # هالفترة، هالمكان ...

FILLERS = ("بكل سهولة", "بسهولة", "بسرعة", "بكل سرور", "بأسرع وقت", "على مدار الساعة")
APP_WORDS = re.compile(r"تطبيق|(?<![A-Za-z])[Aa]pp(?![A-Za-z])")
HARAKAT = re.compile(r"[ً-ْٰ]")
DIGITS = re.compile(r"[0-9٠-٩]")
LATIN_WORD = re.compile(r"[A-Za-z]+")
ARABIC = re.compile(r"[ء-ي]")

INTRO = """أنت تكتب كلام مساعد صوتي لشركة خدمات في قطر يكلّم العميل مباشرة (المتحدث دائمًا هو المساعد، بصيغة المخاطب).
الكلام سيُقرأ بصوت، فاكتبه كما يُنطق في مكالمة حقيقية: طبيعي، مفيد، بلا حشو، بلا تكرار.
كل عنصر في الطلب (slot) = رد واحد. التزم بكل حقوله:
- scenario: موضوع الرد. اختر موقفًا محددًا ومختلفًا كل مرة (موعد، تأخير، تغيير عنوان، سعر، مشكلة دفع، إلخ).
- arabic_variety: msa فصحى مبسطة بلا أي كلمة قطرية. qatari قطري محادثة واضح (مثل: تبي، الحين، شلون، وايد، عشان، اللي، باجر، عقب، أبشر).
  mixed: جملة فصحى واضحة وجملة قطرية واضحة على الأقل.
- english: false = عربي فقط بلا أي حرف لاتيني. true = كلمة أو اسم واجهة أو عبارة قصيرة بالإنجليزية بحروف لاتينية داخل سياق عربي،
  ويبدأ الرد بالعربي. english_style: word كلمة واحدة، ui_label اسم زر أو صفحة، short_phrase عبارة قصيرة.
  اكتب أداة التعريف صراحةً لو تُنطق، مثل «افتح الـApp»، أو بعد اسم عربي، مثل «افتح صفحة My Bookings».
- length: عدد الكلمات والجمل المطلوب بالضبط (words, sentences). الرد القصير ممكن يكون كلمتين أو ثلاث مثل «أبشر، دقيقة وحدة».
- emotion: نبرة الرد (sad خبر مؤسف، happy خبر مفرح، calm توجيه هادئ، angry حزم وانزعاج مهذب مثل تحذير أو تكرار مخالفة
  بدون إهانة للعميل، null عادي). لا تذكر اسم الشعور في الكلام.
- neutral_content: true يعني اكتب محتوى محايدًا يصلح أن يُقال بأي نبرة (لا مؤسف ولا مفرح).
- numbers: true يعني ضمّن رقمًا واحدًا على الأقل (وقت، سعر بالريال، رقم طلب، تاريخ، رقم شقة، مسافة).
  أرقام الهواتف وأرقام الطلبات تُنطق رقمًا رقمًا (صفر خمسة خمسة...)، والأسعار والأوقات تُنطق كعدد كامل.
- الأماكن والشوارع من قطر فقط.
- required_term: إن وُجد فاستخدمه كما هو حرفيًا كاسم مكان.
لكل جملة أرجع حقلين:
  spoken: الجملة كما تُنطق، والأرقام مكتوبة بالكلمات كما يقولها المتحدث بهذا النوع من العربية (لا أرقام إطلاقًا).
  display: نفس الجملة تمامًا لكن الأرقام بالأرقام (4:30، 250 ريال، 0573). إن لم يكن فيها أرقام فهي مطابقة لـ spoken.
أمثلة على القطري المطلوب (لا تنسخها، اكتب مثلها):
«أبشر، الحين أشيك لك على الطلب وأرد عليك.»
«من الدوار خذ يسار وامش سيده، وعقب الإشارة الثانية بتشوف المكان على يمينك.»
«الطلب تأخر شوي بسبب الزحمة، بيوصلك عقب نص ساعة إن شاء الله.»
«إذا تبي تغير الموعد خبرني، وأنا أرتبه لك.»
«ترى العرض يخلص باجر، فلو حاب تحجز لا تتأخر.»
«عساك بخير، وش أقدر أسوي لك اليوم؟»
«الشقة فاضية وتقدر تشوفها متى ما تبي، والسعر وايد مناسب حق المنطقة.»
مثال mixed: «تم تأكيد موعد الزيارة يوم الأحد القادم. وإذا تبي تغيره، كلمني الحين.»
في القطري لا تستخدم كلمات فصحى رسمية مثل: سوف، لكي، الذي، التي، يمكنك، نود، تريد، لقد، ليس.
ممنوع: التشكيل، الوسوم <>، الأقواس المربعة، Markdown، الإيموجي.
تجنب هذه العبارات: بكل سهولة، بسهولة، بسرعة، بكل سرور، بأسرع وقت، على مدار الساعة. اذكر التطبيق مرة واحدة غالبًا ومرتين على الأكثر.
نوّع بداية الردود ولا تبدأ دائمًا بالتحية أو بـ «إذا».
أرجع slot وsentences لكل رد بنفس أرقام وترتيب الطلب."""


# ---------------------------------------------------------------- lexicon

def load_lexicon(path=ROOT / "lexicon.txt"):
    lex = {k: {} for k in ("spell", "place", "name", "word", "ambiguous")}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) != 3 or parts[0] not in lex:
            raise ValueError(f"lexicon.txt line {n}: expected kind|term|replacement, got {line!r}")
        kind, term, repl = (p.strip() for p in parts)
        lex[kind][unicodedata.normalize("NFC", term)] = unicodedata.normalize("NFC", repl)
    return lex


def _term_pattern(terms):
    """Match a term with optional و/ف + ب/ك/ل prefixes, plus the لل form of ال- terms."""
    alts = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    al_terms = [t[1:] for t in terms if t.startswith("ال")]  # الخور -> لخور, so ل+لخور = للخور
    al_alts = "|".join(re.escape(t) for t in sorted(al_terms, key=len, reverse=True))
    parts = [rf"(?<!\w)(?P<pre>[وف]?[بكل]?)(?P<term>{alts})(?!\w)"]
    if al_alts:
        parts.append(rf"(?<!\w)(?P<pre2>[وف]?)ل(?P<alterm>{al_alts})(?!\w)")
    return re.compile("|".join(parts))


class Lexicon:
    def __init__(self, lex):
        self.lex = lex
        self.spell_re = _term_pattern(lex["spell"]) if lex["spell"] else None
        self.base = {**lex["place"], **lex["name"], **lex["word"]}
        self.base_re = _term_pattern(self.base)
        self.places = list(lex["place"])

    def _sub(self, pattern, table, text, hits):
        def repl(m):
            if m.group("term") is not None:
                term = m.group("term")
                hits.append(term)
                return m.group("pre") + table[term]
            term = "ا" + m.group("alterm")
            hits.append(term)
            out = table[term]
            return m.group("pre2") + "ل" + (out[1:] if out.startswith("ا") else out)
        return pattern.sub(repl, text)

    def spell(self, text):
        hits = []
        return (self._sub(self.spell_re, self.lex["spell"], text, hits) if self.spell_re else text), hits

    def pronounce(self, text, required_term=None):
        hits = []
        table, pattern = self.base, self.base_re
        if required_term in self.lex["ambiguous"]:
            table = {**self.base, required_term: self.lex["ambiguous"][required_term]}
            pattern = _term_pattern(table)
        return self._sub(pattern, table, text, hits), list(dict.fromkeys(hits))

    def contains(self, text, term):
        return bool(_term_pattern([term]).search(text))


# ---------------------------------------------------------------- slots

def make_slots(repeats, lexicon, emotions):
    """Balanced grid. Every (variety, English, emotion) combination gets the same attribute cycles
    driven by its own repeat counter, so after 10 repeats each combination has exactly 3 short / 5 medium /
    2 long, after 6 every scenario, after 4 its numbers share, after 5 its pair share."""
    combos = list(product(VARIETIES, (False, True), (None, *emotions)))
    per_variety = len(combos) // len(VARIETIES)
    slots, n = [], 0
    places = lexicon.places + list(lexicon.lex["ambiguous"])[:3]
    for repeat in range(repeats):
        for index, (variety, english, emotion) in enumerate(combos):
            # position inside the variety block: every variety follows exactly the same pattern,
            # so MSA / Qatari / mixed stay balanced on every attribute
            c = index % per_variety
            length = LENGTH_CYCLE[(repeat + c) % len(LENGTH_CYCLE)]
            if variety == "mixed" and length == "short":
                length = "medium"          # mixed needs an MSA sentence and a Qatari sentence
            # ~6% of slots become one neutral text x every emotion (~20% of rows); more would flood the
            # dataset with repeated text
            pair = (repeat + 2 * c) % 15 == 7 and length != "short"
            # scenario/numbers advance once per full length cycle (10 repeats), so they are independent
            # of the length bucket instead of sharing its parity
            block = repeat // len(LENGTH_CYCLE)
            scenario = SCENARIOS[(block + index) % len(SCENARIOS)]   # 30 combos -> 5 per scenario per repeat
            wants_place = (repeat + c) % 3 == 0 and scenario not in NO_PLACE_SCENARIOS
            slot = {
                "slot": n + 1,
                "scenario": scenario,
                "arabic_variety": variety,
                "english": english,
                "english_style": ENGLISH_STYLES[(repeat + c) % 3] if english else None,
                "emotion": None if pair else emotion,
                "neutral_content": pair,
                "numbers": (block + c) % 4 == 1,
                "length": length,
                "required_term": places[n % len(places)] if wants_place else None,
            }
            slots.append(slot)
            n += 1
    return slots


def slot_request(slot):
    """What the model sees for one slot (only the fields it needs)."""
    lim = LENGTHS[slot["length"]]
    sent = sentence_range(slot)
    return {
        "slot": slot["slot"], "scenario": slot["scenario"], "arabic_variety": slot["arabic_variety"],
        "english": slot["english"], "english_style": ENGLISH_STYLE_AR.get(slot["english_style"]),
        "emotion": slot["emotion"], "neutral_content": slot["neutral_content"], "numbers": slot["numbers"],
        "length": {"words": f"{lim['words'][0]}-{lim['words'][1]}", "sentences": f"{sent[0]}-{sent[1]}"},
        "required_term": slot["required_term"],
    }


# ---------------------------------------------------------------- OpenAI

# USD per 1M tokens (input, output). Check https://openai.com/api/pricing before trusting the totals.
PRICES = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00), "gpt-4.1-nano": (0.10, 0.40)}
SPEECH_WPS = 2.1   # words per second, measured on the teacher's WAVs (1.84-2.42)


class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.by_model = {}

    def add(self, model, usage):
        with self.lock:
            m = self.by_model.setdefault(model, {"requests": 0, "input": 0, "output": 0})
            m["requests"] += 1
            m["input"] += usage.get("input_tokens", 0)
            m["output"] += usage.get("output_tokens", 0)

    def report(self):
        total, lines = 0.0, []
        for model, m in self.by_model.items():
            pin, pout = PRICES.get(model, (None, None))
            cost = (m["input"] * pin + m["output"] * pout) / 1e6 if pin is not None else None
            total += cost or 0.0
            lines.append(f"  {model}: {m['requests']} requests, {m['input']:,} in / {m['output']:,} out tokens"
                         + (f", ~${cost:.3f}" if cost is not None else ", price unknown"))
        return lines, total


USAGE = Usage()

def openai_call(slots, model, key, timeout=120):
    sentence = {
        "type": "object",
        "properties": {"spoken": {"type": "string"}, "display": {"type": "string"}},
        "required": ["spoken", "display"], "additionalProperties": False,
    }
    item = {
        "type": "object",
        "properties": {
            "slot": {"type": "integer"},
            "sentences": {"type": "array", "items": sentence, "minItems": 1, "maxItems": 5},
        },
        "required": ["slot", "sentences"], "additionalProperties": False,
    }
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": item}},
              "required": ["rows"], "additionalProperties": False}
    body = {
        "model": model, "instructions": INTRO, "store": False,
        "input": json.dumps([slot_request(s) for s in slots], ensure_ascii=False),
        "text": {"format": {"type": "json_schema", "name": "tts_batch", "strict": True, "schema": schema}},
    }
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode("utf-8"),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise ValueError(f"OpenAI returned HTTP {error.code}: "
                         f"{error.read(1200).decode('utf-8', errors='replace')}") from None
    except URLError as error:
        raise ValueError(f"OpenAI request failed: {error}") from None
    USAGE.add(model, result.get("usage") or {})
    if result.get("status") != "completed":
        raise ValueError(f"OpenAI response status: {result.get('status')}")
    output = [part["text"] for message in result["output"]
              for part in message.get("content", []) if part["type"] == "output_text"]
    if not output:
        raise ValueError("OpenAI returned no usable text.")
    return json.loads("".join(output))["rows"]


# ---------------------------------------------------------------- validation

def _clean(s):
    """NFC, single spaces, and no harakat (shakl/tanween like «شكرًا» -> «شكرا»): training text is undiacritized."""
    s = HARAKAT.sub("", unicodedata.normalize("NFC", s)).strip()
    return re.sub(r"\s+", " ", s)


def sentence_range(slot):
    smin, smax = LENGTHS[slot["length"]]["sentences"]
    if slot["arabic_variety"] == "mixed":     # needs one MSA and one Qatari sentence
        smin, smax = max(2, smin), max(2, smax)
    return smin, smax


def dialect_markers(sentence):
    strong, weak = [], []
    for tok in re.findall(r"[ء-ي]+", sentence):
        cands = [tok] + ([tok[1:]] if tok[0] in "وف" and len(tok) > 3 else [])
        if any(c in QA_STRONG for c in cands):
            strong.append(tok)
        elif any(c in QA_WEAK or QA_WEAK_PREFIX.match(c) for c in cands):
            weak.append(tok)
    return strong, weak


class Diversity:
    """Cross-row repetition limits, shared by all worker threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.texts, self.openers, self.grams = set(), Counter(), Counter()

    def register(self, text):
        """Count a text accepted in an earlier (resumed) run without checking it."""
        if text in self.texts:
            return
        opener, grams = self._keys(text)
        self.texts.add(text)
        self.openers[opener] += 1
        self.grams.update(grams)

    @staticmethod
    def _keys(text):
        words = re.findall(r"\w+", text)
        opener = " ".join(words[:3])
        grams = {" ".join(words[i:i + 4]) for i in range(len(words) - 3)}
        return opener, grams

    def admit(self, text, short):
        opener, grams = self._keys(text)
        with self.lock:
            n = len(self.texts)                 # limits loosen slowly as the dataset grows
            if text in self.texts:
                return "duplicate text"
            if self.openers[opener] >= max(3 if short else 2, n // 60):
                return f"opener repeated: {opener}"
            hot = [g for g in grams if self.grams[g] >= max(3, n // 40)]
            if hot:
                return f"4-gram repeated: {hot[0]}"
            self.texts.add(text)
            self.openers[opener] += 1
            self.grams.update(grams)
            return None


def validate(slot, row, lexicon):
    """Return (spoken_sentences, display_sentences, info) or raise ValueError."""
    sid = slot["slot"]
    spoken = [_clean(s["spoken"]) for s in row["sentences"]]
    display = [_clean(s["display"]) for s in row["sentences"]]
    if not all(spoken) or len(spoken) != len(display):
        raise ValueError(f"slot {sid}: empty sentence")
    spoken = [lexicon.spell(s)[0] for s in spoken]
    display = [lexicon.spell(s)[0] for s in display]
    text = " ".join(spoken)
    if re.search(r"[<>\[\]\r\n*#]", text):
        raise ValueError(f"slot {sid}: tags or markup in text")
    words = text.split()
    lim = LENGTHS[slot["length"]]
    lo, hi = lim["words"]
    if slot["emotion"] == "sad" and slot["length"] == "long":
        lo, hi = 30, 60
    lo, hi = max(2, int(lo * 0.9)), round(hi * 1.1)   # ~10% tolerance around the requested range
    if not lo <= len(words) <= hi:
        raise ValueError(f"slot {sid}: {len(words)} words, want {lo}-{hi}")
    smin, smax = sentence_range(slot)
    if not smin <= len(spoken) <= smax:
        raise ValueError(f"slot {sid}: {len(spoken)} sentences, want {smin}-{smax}")

    # numbers
    if DIGITS.search(text):
        raise ValueError(f"slot {sid}: digits in spoken text")
    disp = " ".join(display)
    if slot["numbers"]:
        if not DIGITS.search(disp):
            raise ValueError(f"slot {sid}: numbers requested but display has no digits")
    elif DIGITS.search(disp):
        raise ValueError(f"slot {sid}: unexpected digits")

    # English
    latin = LATIN_WORD.findall(text)
    if bool(latin) != slot["english"]:
        raise ValueError(f"slot {sid}: English presence {bool(latin)} != {slot['english']}")
    if any(w.lower() in LEAKED for w in latin):
        raise ValueError(f"slot {sid}: field name leaked into text: {latin}")
    if latin:
        arabic_words = sum(bool(ARABIC.search(w)) for w in words)
        max_latin = 2 if slot["length"] == "short" else 6
        if not ARABIC.match(text) or len(latin) > max_latin or arabic_words < 0.6 * len(words):
            raise ValueError(f"slot {sid}: English must stay a small Arabic-led insert")

    # dialect
    per_sentence = [dialect_markers(s) for s in spoken]
    strong = [t for s, _ in per_sentence for t in s]
    weak = [t for _, w in per_sentence for t in w]
    variety = slot["arabic_variety"]
    other = [w for w in re.findall(r"[ء-ي]+", text) if w in NON_QATARI or w[1:] in NON_QATARI]
    if other:
        raise ValueError(f"slot {sid}: non-Qatari dialect words: {other[:3]}")
    if variety == "msa" and strong:
        raise ValueError(f"slot {sid}: Qatari markers in MSA: {strong[:3]}")
    if variety == "qatari":
        formal = [w for w in re.findall(r"[ء-ي]+", text) if w in MSA_ONLY or w[1:] in MSA_ONLY]
        if formal:
            raise ValueError(f"slot {sid}: formal MSA words in Qatari: {formal[:3]}")
        need = 1 if len(words) <= 8 else max(2, len(words) // 15)
        if len(strong) + len(weak) < need:
            raise ValueError(f"slot {sid}: Qatari too weak ({len(strong) + len(weak)} markers, need {need})")
    if variety == "mixed":
        if not strong:
            raise ValueError(f"slot {sid}: mixed has no Qatari sentence")
        if not any(not s and not w for s, w in per_sentence):
            raise ValueError(f"slot {sid}: mixed has no MSA sentence")

    # style
    fillers = [f for f in FILLERS if f in text]
    if fillers:
        raise ValueError(f"slot {sid}: filler phrase {fillers[0]}")
    if len(APP_WORDS.findall(text)) > 2:
        raise ValueError(f"slot {sid}: app mentioned more than twice")
    if slot["required_term"] and not lexicon.contains(text, slot["required_term"]):
        raise ValueError(f"slot {sid}: missing required term {slot['required_term']}")
    return spoken, display, {"qatari_markers": strong + weak, "english_word_count": len(latin)}


# ---------------------------------------------------------------- tags + rendering

def plan_events(slot, spoken, emotion, rate, rng):
    """Pick at most one event and where it goes: (event, sentence_index, 'before'|'comma').

    Placement follows what each sound means:
      sigh / crying / gasp      reaction at the very start
      laugh                     after the first sentence (start if there is only one)
      whispering                before the last sentence: the bot whispers from the tag to the end
      cough / breath / long-pause  between sentences (breath may open a one-sentence row)
      short-pause               after a comma, else between sentences
    """
    if slot["length"] == "short" or rng.random() >= rate:
        return None
    weights = EVENT_WEIGHTS.get(emotion, EVENT_WEIGHTS[None])
    event = rng.choices(list(weights), weights=list(weights.values()))[0]
    n = len(spoken)
    multi = n > 1
    if event in ("sigh", "crying", "gasp"):
        return (event, 0, "before")
    if event == "laugh":
        return ("laugh", 1 if multi else 0, "before")
    if event == "whispering":
        return ("whispering", n - 1, "before")
    if event == "short-pause":
        with_comma = [i for i, s in enumerate(spoken) if "،" in s]
        if with_comma:
            return ("short-pause", rng.choice(with_comma), "comma")
        event = "breath"                      # nowhere natural for a short pause: breathe instead
    if not multi:
        return ("breath", 0, "before") if event in ("breath", "long-pause", "cough") else None
    return (event, rng.randrange(1, n), "before")


def render(sentences, emotion, event, tag_of):
    parts = []
    for i, s in enumerate(sentences):
        if event and event[1] == i:
            name, _, where = event
            if where == "before":
                parts.append(tag_of(name))
            else:
                head, tail = s.split("،", 1)
                s = f"{head}، {tag_of(name)} {tail.strip()}"
        parts.append(s)
    out = " ".join(parts)
    return (f"<{emotion}> " + out) if emotion else out


def build_rows(slot, spoken, display, info, lexicon, emotions, event_rate, model):
    variants = [None, *emotions] if slot["neutral_content"] else [slot["emotion"]]
    pronounced = []
    hits = []
    for s in spoken:
        p, h = lexicon.pronounce(s, slot["required_term"])
        pronounced.append(p)
        hits += h
    rows = []
    for emotion in variants:
        rng = random.Random(f"{slot['slot']}-{emotion}")
        event = plan_events(slot, spoken, emotion, event_rate, rng)
        rid = f"{slot['slot']:05d}" + (f"-{emotion or 'neutral'}" if slot["neutral_content"] else "")
        rows.append({
            "id": rid,
            "slot": slot["slot"],
            "pair_id": slot["slot"] if slot["neutral_content"] else None,
            "scenario": slot["scenario"],
            "arabic_variety": slot["arabic_variety"],
            "english": slot["english"],
            "english_style": slot["english_style"],
            "emotion": emotion,
            "length": slot["length"],
            "numbers": slot["numbers"],
            "required_term": slot["required_term"],
            "sentences": spoken,
            "text": " ".join(spoken),
            "text_display": " ".join(display),
            "events": [event[0]] if event else [],
            "train_text": render(spoken, emotion, event, lambda e: f"<{e}>"),
            "teacher_text": render(pronounced, emotion, event, EVENT_TEACHER.get),
            "lexicon_hits": list(dict.fromkeys(hits)),
            "word_count": len(" ".join(spoken).split()),
            "model": model,
            **info,
        })
    return rows


# ---------------------------------------------------------------- driver

class RowWriter:
    """Appends rows to the output JSONL the moment a slot is accepted, so a crash loses nothing."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.file = path.open("a", encoding="utf-8")

    def write(self, rows):
        with self.lock:
            if self.file.closed:          # a worker finishing after Ctrl+C: the slot is simply redone on resume
                return
            self.file.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        with self.lock:
            self.file.close()


def read_rows(path, log=print):
    """Rows already in an output file. A half-written last line (hard crash) is dropped from the file."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows, good = [], []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
            good.append(line)
        except json.JSONDecodeError:
            if n != len(lines):
                raise ValueError(f"{path} line {n} is not valid JSON; fix or remove it before resuming.") from None
            log(f"dropping a half-written last line in {path}")
            path.write_text("".join(g + "\n" for g in good), encoding="utf-8")
    return rows


def run_settings(args, emotions, model, dialect_model):
    """Everything that changes the slot plan or the rows; a resume must match it."""
    lexicon_hash = hashlib.sha256((ROOT / "lexicon.txt").read_bytes()).hexdigest()[:16]
    return {"emotions": emotions, "event_rate": args.event_rate, "model": model,
            "model_dialect": dialect_model, "lexicon": lexicon_hash, "generator": GENERATOR_VERSION}


def run(slots, call, lexicon, emotions, event_rate, model, batch_size=6, workers=4, attempts=5, log=print,
        diversity=None, on_rows=None):
    diversity = diversity or Diversity()

    def process(batch):
        pending = {s["slot"]: s for s in batch}
        rows, errors = [], {}
        for _ in range(attempts):
            if not pending:
                break
            try:
                candidates = call(list(pending.values()))
            except ValueError as error:
                errors["request"] = str(error)
                continue
            for cand in candidates:
                slot = pending.get(cand.get("slot"))
                if slot is None:
                    continue
                try:
                    spoken, display, info = validate(slot, cand, lexicon)
                    reason = diversity.admit(" ".join(spoken), slot["length"] == "short")
                    if reason:
                        raise ValueError(f"slot {slot['slot']}: {reason}")
                except ValueError as error:
                    errors[slot["slot"]] = str(error)
                    continue
                new = build_rows(slot, spoken, display, info, lexicon, emotions, event_rate, model)
                if on_rows:
                    on_rows(new)
                rows += new
                errors.pop(slot["slot"], None)
                del pending[slot["slot"]]
        for sid in pending:
            log(f"  skipped slot {sid}: {errors.get(sid) or errors.get('request', 'no valid answer')}")
        return rows, list(pending.values())

    batches = [slots[i:i + batch_size] for i in range(0, len(slots), batch_size)]
    rows, skipped = [], []
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        for future in [ex.submit(process, b) for b in batches]:
            r, s = future.result()
            rows += r
            skipped += s
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)   # stop queued batches; Ctrl+C returns quickly
        raise
    ex.shutdown()
    return sorted(rows, key=lambda r: r["id"]), skipped


def load_dotenv(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def summarize(rows, skipped, log=print):
    words = sum(r["word_count"] for r in rows)
    unique = sum(r["word_count"] for r in rows if not r["pair_id"] or r["emotion"] is None)
    log(f"rows={len(rows)} skipped_slots={skipped} words={words} (unique {unique}) "
        f"~{words / SPEECH_WPS / 3600:.2f} h of speech at {SPEECH_WPS} w/s")
    for key in ("arabic_variety", "length", "emotion", "english", "numbers", "scenario"):
        cnt, hrs = Counter(), Counter()
        for r in rows:
            cnt[str(r[key])] += 1
            hrs[str(r[key])] += r["word_count"] / SPEECH_WPS / 3600
        log(f"  {key}: " + ", ".join(f"{k}={cnt[k]} ({hrs[k]:.2f}h)" for k in sorted(cnt)))
    log("  events: " + ", ".join(f"{k}={v}" for k, v in Counter(e for r in rows for e in r["events"]).items()))
    log(f"  paired texts: {len({r['pair_id'] for r in rows if r['pair_id']})}")
    lines, total = USAGE.report()
    if lines:
        log("LLM usage:")
        for line in lines:
            log(line)
        log(f"  total ~${total:.3f}  -> ~${total / max(words / SPEECH_WPS / 3600, 1e-9):.2f} per hour of speech")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=1,
                        help="Times to repeat the variety x English x emotion grid "
                             "(3 x 2 x (1 + emotions) slots each = 30 with the default emotions).")
    parser.add_argument("--model", default=None, help="Default: $OPENAI_MODEL or gpt-4.1-mini.")
    parser.add_argument("--model-dialect", default=None,
                        help="Optional stronger model for qatari/mixed slots (default: same as --model).")
    parser.add_argument("--output", type=Path,
                        help="JSONL file. Rows are appended as they are accepted; running the same command "
                             "again resumes it (a larger --repeats extends it).")
    parser.add_argument("--emotions", default=",".join(DEFAULT_EMOTIONS),
                        help="Comma-separated emotion tags confirmed on the teacher bot.")
    parser.add_argument("--event-rate", type=float, default=0.45, help="Share of non-short rows with one event tag.")
    parser.add_argument("--topup-rounds", type=int, default=4,
                        help="Extra rounds that retry skipped slots so the grid stays balanced.")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Print the slot plan, no API call.")
    args = parser.parse_args()

    load_dotenv()
    model = args.model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
    emotions = [e.strip() for e in args.emotions.split(",") if e.strip()]
    if any(not re.fullmatch(r"[a-z][a-z_]*", e) for e in emotions):
        parser.error("Emotions must be lowercase ASCII words, e.g. sad,happy,calm.")
    if not 1 <= args.repeats <= 200:
        parser.error("--repeats must be between 1 and 200.")
    try:
        lexicon = Lexicon(load_lexicon())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Lexicon error: {error}\n")
    slots = make_slots(args.repeats, lexicon, emotions)
    if args.dry_run:
        print(json.dumps([slot_request(s) for s in slots[:8]], ensure_ascii=False, indent=1))
        print(f"... {len(slots)} slots; lengths={dict(Counter(s['length'] for s in slots))} "
              f"pairs={sum(s['neutral_content'] for s in slots)} numbers={sum(s['numbers'] for s in slots)}")
        return
    if not args.output:
        parser.error("--output is required.")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        parser.error("Set OPENAI_API_KEY (environment or .env).")
    dialect_model = args.model_dialect or model
    err = lambda msg: print(msg, file=sys.stderr)  # noqa: E731

    # ---- resume bookkeeping: <output>.meta.json records the settings the file was made with ----
    settings = run_settings(args, emotions, model, dialect_model)
    meta_path = args.output.with_name(args.output.name + ".meta.json")
    try:
        existing = read_rows(args.output, log=err)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    if existing or meta_path.exists():
        if not meta_path.exists():
            parser.error(f"{args.output} has rows but no {meta_path.name}, so it can't be resumed safely. "
                         "Choose a new --output.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["settings"] != settings:
            diff = {k: (meta["settings"].get(k), v) for k, v in settings.items() if meta["settings"].get(k) != v}
            parser.error(f"{args.output} was made with different settings {diff}. "
                         "Use the original settings to resume, or a new --output.")
        if args.repeats < meta["repeats"]:
            parser.error(f"{args.output} was planned with --repeats {meta['repeats']}; use at least that.")
    meta_path.write_text(json.dumps({"settings": settings, "repeats": args.repeats}, indent=1), encoding="utf-8")

    done = {row["slot"] for row in existing}
    diversity = Diversity()
    for row in existing:
        diversity.register(row["text"])
    if done:
        print(f"Resuming {args.output}: {len(done)} slots already done "
              f"({len(existing)} rows), {sum(s['slot'] not in done for s in slots)} to go.", file=sys.stderr)
    slots = [s for s in slots if s["slot"] not in done]

    groups = [(model, [s for s in slots if s["arabic_variety"] == "msa"]),
              (dialect_model, [s for s in slots if s["arabic_variety"] != "msa"])]
    if dialect_model == model:
        groups = [(model, slots)]
    writer = RowWriter(args.output)
    skipped = []
    try:
        for group_model, group in groups:
            todo = group
            for round_no in range(1 + args.topup_rounds):     # top-up rounds keep the grid balanced
                if not todo:
                    break
                if round_no:
                    err(f"top-up round {round_no}: retrying {len(todo)} skipped slots ({group_model})")
                _, todo = run(todo, lambda batch, m=group_model: openai_call(batch, m, key), lexicon, emotions,
                              args.event_rate, group_model, args.batch_size, args.workers,
                              log=err, diversity=diversity, on_rows=writer.write)
            skipped += todo
    except KeyboardInterrupt:
        writer.close()
        parser.exit(130, f"\nInterrupted. Everything accepted so far is in {args.output}; "
                         "run the same command again to continue.\n")
    writer.close()
    rows = read_rows(args.output, log=err)
    print(f"{args.output}: {len(rows)} rows"
          + (f"; {len(skipped)} slots still missing, run the same command again to retry them" if skipped else ""))
    summarize(rows, len(skipped))


if __name__ == "__main__":
    main()
