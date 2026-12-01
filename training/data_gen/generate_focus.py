"""Focus hour: ~1 h of extra teacher-bot text aimed at what the fine-tuned TTS gets wrong (Python 3.10+, stdlib only).

Categories (slot counts for --scale 1, ~1 h of speech):
  numbers     220  every way a number shows up: counts, prices, percents, dates, times, phone and order
                   numbers, decimals, ranges, areas, apartment/floor numbers; extra weight on 9, 10 and the forms
                   built on them (19, 90, 99, 900, 9000, 10000 ...)
  ebla         70  the company name EBLA, written in English, inside technical sentences (API, dashboard, AI ...)
  realestate  100  التملك / يتملك / امتلاك / الملكية / التسجيل العقاري ... (Qatar property)
  places       70  Qatar places from lexicon.txt

Numbers: the LLM writes the text WITH digits ("display"); the spoken text is made by the same verbalizer the
Speech Studio runs before the model (nemo-streaming/speech_service/tts/numbers.py), so the model trains on exactly
the words it will be asked to say.

Everything else matches generate.py: same validation, lexicon (lexicon.txt + lexicon-focus.txt), event tags and
row format, so collect_telegram.py takes the output as is. IDs start at 90001 (no clash with batch-10h).

  python generate_focus.py --dry-run
  python generate_focus.py --output focus-1h.jsonl          # resumable; also writes focus-1h.review.html
  python collect_telegram.py --input focus-1h.jsonl --output production-focus
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import generate as g

ROOT = Path(__file__).resolve().parent
NUMBERS_PY = ROOT.parents[1] / "speech_service" / "tts" / "numbers.py"   # the Speech Studio verbalizer (this repo)
FOCUS_VERSION = 1
FIRST_ID = 90001
COUNTS = {"numbers": 220, "ebla": 70, "realestate": 100, "places": 70}
EMOTION_CYCLE = (None, None, "happy", None, "calm", None, "sad", None, "angry", None)
LENGTH_CYCLE = ("medium", "medium", "long", "medium", "short", "medium", "long", "medium")

TECH = ["API", "dashboard", "AI", "platform", "cloud", "login", "update", "chatbot", "integration", "support ticket",
        "account", "password reset", "data", "server", "voice agent", "speech-to-text", "text-to-speech", "analytics",
        "workflow", "app", "Settings", "Sign in", "Live Chat", "Dashboard", "My Account", "Help Center"]
REAL_ESTATE = ["التملك الحر", "مناطق التملك الحر", "يتملك", "التملك", "تملكا حرا", "امتلاك", "ممتلكات", "الملكية",
               "سند الملكية", "صك الملكية", "التسجيل العقاري", "القطاع العقاري", "الهيئة العامة لتنظيم القطاع العقاري",
               "عقد الإيجار", "المستأجر", "المالك", "الوسيط العقاري", "الرهن العقاري", "التقييم العقاري",
               "الإقامة الدائمة", "رسوم التسجيل", "الوحدة السكنية", "المطور العقاري", "حق الانتفاع", "العقارات"]

FOCUS_NUMS = [9, 10, 19, 90, 99, 109, 190, 900, 910, 990, 1009, 1900, 9000, 9900, 10000, 19000, 90000, 900000]
NOUNS = ["أيام", "دقائق", "ساعات", "شهور", "سنوات", "غرف", "طلبات", "أشخاص", "ليالي", "قطع", "زيارات", "مواقف"]
PERIOD = ["صباحا", "مساء", "الصبح", "في الليل", "العصر"]


def load_numbers(path):
    spec = importlib.util.spec_from_file_location("speech_numbers", path)
    if not spec or not path.exists():
        raise SystemExit(f"numbers.py not found at {path} (use --numbers-py)")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def money(n):
    return f"{n:,}"


def number_target(rng, focus):
    """One number the text must contain: (phrase for the LLM, exact digits that must appear)."""
    n = rng.choice(FOCUS_NUMS) if focus else rng.choice([rng.randint(0, 20), rng.randint(21, 99), rng.randint(100, 999),
                                                       rng.randint(1000, 9999), rng.randint(10, 99) * 1000])
    small = n if n <= 31 else rng.choice([9, 10, 19, 29, 30]) if focus else rng.randint(1, 30)
    kind = rng.choice(["count", "price", "price", "percent", "date", "time", "time", "phone", "order", "decimal",
                       "range", "area", "unit", "year"])
    if kind == "count":
        v = str(min(n, 900) if n > 900 else n)
        return f"{v} {rng.choice(NOUNS)}", v
    if kind == "price":
        v = money(n if n >= 9 else n + 9)
        return f"{v} ريال", v
    if kind == "percent":
        v = f"{rng.choice([9, 10, 19, 90] if focus else [5, 12, 15, 20, 25, 30, 50, 75])}%"
        return f"نسبة {v}", v
    if kind == "date":
        v = f"{small:02d}/{rng.choice([9, 10] if focus else range(1, 13)):02d}/{rng.randint(2025, 2030)}"
        return f"تاريخ {v}", v
    if kind == "time":
        h = rng.choice([9, 10] if focus else range(1, 13))
        v = f"{h}:{rng.choice(['00', '15', '30', '45', '10', '20', '40', '50'])}"
        return f"الساعة {v} {rng.choice(PERIOD)}", v
    if kind == "phone":
        v = rng.choice("3567") + "".join(rng.choice("0123456789" if not focus else "0919109") for _ in range(7))
        return f"رقم الجوال {v}", v
    if kind == "order":
        v = "0" + "".join(rng.choice("0123456789") for _ in range(rng.randint(3, 5))) if rng.random() < 0.5 else \
            "".join(rng.choice("123456789") for _ in range(7))
        return f"رقم الطلب {v}", v
    if kind == "decimal":
        v = rng.choice(["9.5", "10.5", "2.5", "1.5", "19.9", "0.5", "3.75", "10.25"] if focus else
                       ["2.5", "1.5", "4.5", "7.5", "0.5", "3.25", "12.5"])
        return f"{v} كيلو", v
    if kind == "range":
        v = rng.choice(["9-10", "10-12", "9-19", "90-100", "10-15"] if focus else ["2-3", "3-5", "5-7", "15-20", "30-45"])
        return f"من {v.replace('-', ' إلى ')} (اكتبها {v})", v
    if kind == "area":
        v = money(rng.choice([90, 99, 109, 190, 900, 1900, 10000] if focus else [85, 120, 150, 240, 350, 600, 1200]))
        return f"{v} متر مربع", v
    if kind == "unit":
        v = str(rng.choice([9, 10, 19, 90, 109, 910, 1009] if focus else [3, 12, 27, 45, 204, 315, 1203]))
        return f"{rng.choice(['شقة رقم', 'فيلا رقم', 'الطابق', 'مبنى رقم', 'الدور'])} {v}", v
    v = str(rng.choice([2009, 2010, 2019, 2029, 2030, 1990, 1999] if focus else [2024, 2025, 2026, 2027, 2028]))
    return f"سنة {v}", v


def make_slots(scale, lexicon, seed):
    rng = random.Random(seed)
    places = list(lexicon.places)
    slots, n = [], FIRST_ID
    for focus, count in COUNTS.items():
        for i in range(round(count * scale)):
            variety = g.VARIETIES[i % 3]
            length = LENGTH_CYCLE[(i // 3) % len(LENGTH_CYCLE)]
            emotion = EMOTION_CYCLE[(i + i // 3) % len(EMOTION_CYCLE)]
            english = focus == "ebla"
            numbers, terms = [], []
            if focus == "numbers":
                if length == "short":
                    length = "medium"
                numbers = [number_target(rng, True), number_target(rng, i % 2 == 0)]
                scenario = g.SCENARIOS[i % len(g.SCENARIOS)]
            elif focus == "ebla":
                terms = ["EBLA"]
                scenario = "خدمات EBLA التقنية"
                if rng.random() < 0.25:
                    numbers = [number_target(rng, rng.random() < 0.5)]
            elif focus == "realestate":
                if length == "short":
                    length = "medium"
                terms = rng.sample(REAL_ESTATE, 2 if length == "long" else 1)
                scenario = "عقار"
                if rng.random() < 0.4:
                    numbers = [number_target(rng, rng.random() < 0.5)]
            else:
                terms = [places[i % len(places)]]
                scenario = rng.choice(["زيارة", "اتجاهات", "توصيل", "عقار"])
                if rng.random() < 0.4:
                    numbers = [number_target(rng, rng.random() < 0.5)]
            if numbers and length == "short":
                length = "medium"
            slots.append({
                "slot": n, "focus": focus, "scenario": scenario, "arabic_variety": variety,
                "english": english, "english_style": g.ENGLISH_STYLES[i % 3] if english else None,
                "tech_term": rng.choice(TECH) if english else None,
                "emotion": emotion, "neutral_content": False, "numbers": bool(numbers), "length": length,
                "targets": numbers, "terms": terms, "required_term": terms[0] if terms and focus != "ebla" else None,
            })
            n += 1
    return slots


INTRO = g.INTRO.split("لكل جملة أرجع حقلين:")[0] + """\
حقول إضافية في هذا الطلب:
- numbers_required: قائمة أرقام يجب أن تظهر في الرد. اكتب كل رقم بالأرقام الإنجليزية (0-9) بنفس الشكل حرفيًا
  (مثل 1,250 أو 09/10/2026 أو 9:30 أو 0573)، في سياق طبيعي يناسب نوعه. لا تكتب الأرقام بالكلمات، ولا تضف أرقامًا أخرى.
  إن كانت القائمة فارغة فلا تكتب أي رقم.
- terms_required: كلمات أو عبارات يجب أن تظهر في الرد كما هي حرفيًا (يمكن أن تسبقها و/ف/ب/ل/ال حسب السياق الطبيعي).
- EBLA: اسم الشركة، يُكتب دائمًا بالإنجليزية بحروف كبيرة EBLA. عندما يُطلب فالمساعد يتكلم باسم EBLA أو عن خدماتها التقنية
  (ذكاء اصطناعي، مساعدات صوتية، منصات وتطبيقات)، ويستخدم tech_term بالإنجليزية في سياق عربي.
لكل جملة أرجع نصها فقط في حقل text، بالأرقام بالأرقام.
أرجع slot وsentences لكل رد بنفس أرقام وترتيب الطلب."""


def slot_request(s):
    lim = g.LENGTHS[s["length"]]
    sent = g.sentence_range(s)
    return {"slot": s["slot"], "scenario": s["scenario"], "arabic_variety": s["arabic_variety"],
            "english": s["english"], "english_style": g.ENGLISH_STYLE_AR.get(s["english_style"]),
            "tech_term": s["tech_term"], "emotion": s["emotion"],
            "length": {"words": f"{lim['words'][0]}-{lim['words'][1]}", "sentences": f"{sent[0]}-{sent[1]}"},
            "numbers_required": [p for p, _ in s["targets"]], "terms_required": s["terms"]}


def openai_call(slots, model, key, timeout=150):
    item = {"type": "object", "properties": {
        "slot": {"type": "integer"},
        "sentences": {"type": "array", "minItems": 1, "maxItems": 5, "items": {
            "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}}},
        "required": ["slot", "sentences"], "additionalProperties": False}
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": item}},
              "required": ["rows"], "additionalProperties": False}
    body = {"model": model, "instructions": INTRO, "store": False,
            "input": json.dumps([slot_request(s) for s in slots], ensure_ascii=False),
            "text": {"format": {"type": "json_schema", "name": "tts_focus", "strict": True, "schema": schema}}}
    req = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode("utf-8"), method="POST",
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as r:
            result = json.load(r)
    except HTTPError as e:
        raise ValueError(f"OpenAI HTTP {e.code}: {e.read(800).decode('utf-8', 'replace')}") from None
    except (URLError, TimeoutError) as e:
        raise ValueError(f"OpenAI request failed: {e}") from None
    g.USAGE.add(model, result.get("usage") or {})
    if result.get("status") != "completed":
        raise ValueError(f"OpenAI status {result.get('status')}")
    out = "".join(p["text"] for m in result["output"] for p in m.get("content", []) if p["type"] == "output_text")
    return json.loads(out)["rows"]


def validate(slot, row, lexicon, verbalize):
    sid = slot["slot"]
    display = [lexicon.spell(g._clean(s["text"]))[0] for s in row["sentences"]]
    if not all(display):
        raise ValueError(f"slot {sid}: empty sentence")
    disp = " ".join(display)
    if re.search(r"[<>\[\]\r\n*#]", disp):
        raise ValueError(f"slot {sid}: tags or markup")
    for phrase, must in slot["targets"]:
        if not re.search(rf"(?<![\d,.:/]){re.escape(must)}(?![\d,]|[.:/]\d)", disp):
            raise ValueError(f"slot {sid}: missing number {must}")
    if not slot["targets"] and g.DIGITS.search(disp):
        raise ValueError(f"slot {sid}: unexpected digits")
    spoken = [g._clean(verbalize(s)) for s in display]
    text = " ".join(spoken)
    if g.DIGITS.search(text):
        raise ValueError(f"slot {sid}: digits left after verbalizing: {text[:80]}")
    words = text.split()
    lo, hi = g.LENGTHS[slot["length"]]["words"]
    lo, hi = max(2, int(lo * 0.9)), round(hi * (1.3 if slot["targets"] else 1.1))   # numbers grow when spelled out
    if not lo <= len(words) <= hi:
        raise ValueError(f"slot {sid}: {len(words)} words, want {lo}-{hi}")
    smin, smax = g.sentence_range(slot)
    if not smin <= len(spoken) <= smax:
        raise ValueError(f"slot {sid}: {len(spoken)} sentences, want {smin}-{smax}")
    latin = g.LATIN_WORD.findall(text)
    if bool(latin) != slot["english"]:
        raise ValueError(f"slot {sid}: English presence {bool(latin)} != {slot['english']}")
    if slot["english"]:
        if "EBLA" not in latin:
            raise ValueError(f"slot {sid}: EBLA missing (must be written EBLA)")
        arabic_words = sum(bool(g.ARABIC.search(w)) for w in words)
        if not g.ARABIC.match(text) or len(latin) > (3 if slot["length"] == "short" else 7) or arabic_words < 0.55 * len(words):
            raise ValueError(f"slot {sid}: English must stay a small Arabic-led insert")
    for t in slot["terms"]:
        if t != "EBLA" and not lexicon.contains(text, t):
            raise ValueError(f"slot {sid}: missing term {t}")
    per = [g.dialect_markers(s) for s in spoken]
    strong = [t for s, _ in per for t in s]
    weak = [t for _, w in per for t in w]
    toks = re.findall(r"[ء-ي]+", text)
    if any(w in g.NON_QATARI or w[1:] in g.NON_QATARI for w in toks):
        raise ValueError(f"slot {sid}: non-Qatari dialect words")
    v = slot["arabic_variety"]
    if v == "msa" and strong:
        raise ValueError(f"slot {sid}: Qatari markers in MSA: {strong[:3]}")
    if v == "qatari":
        if any(w in g.MSA_ONLY or w[1:] in g.MSA_ONLY for w in toks):
            raise ValueError(f"slot {sid}: formal MSA words in Qatari")
        if len(strong) + len(weak) < (1 if len(words) <= 8 else max(2, len(words) // 18)):
            raise ValueError(f"slot {sid}: Qatari too weak")
    if v == "mixed" and (not strong or not any(not s and not w for s, w in per)):
        raise ValueError(f"slot {sid}: mixed needs one MSA and one Qatari sentence")
    if any(f in text for f in g.FILLERS):
        raise ValueError(f"slot {sid}: filler phrase")
    return spoken, display, {"qatari_markers": strong + weak, "english_word_count": len(latin)}


def run(slots, call, lexicon, verbalize, args, model, writer, diversity, log):
    def process(batch):
        pending, errors, n_ok = {s["slot"]: s for s in batch}, {}, 0
        for _ in range(5):
            if not pending:
                break
            try:
                cands = call(list(pending.values()))
            except ValueError as e:
                errors["request"] = str(e)
                continue
            for c in cands:
                slot = pending.get(c.get("slot"))
                if slot is None:
                    continue
                try:
                    spoken, display, info = validate(slot, c, lexicon, verbalize)
                    reason = diversity.admit(" ".join(spoken), slot["length"] == "short")
                    if reason:
                        raise ValueError(f"slot {slot['slot']}: {reason}")
                except ValueError as e:
                    errors[slot["slot"]] = str(e)
                    continue
                rows = g.build_rows(slot, spoken, display, info, lexicon, [], args.event_rate, model)
                for r in rows:
                    r.update(focus=slot["focus"], targets=[m for _, m in slot["targets"]], terms=slot["terms"])
                writer.write(rows)
                n_ok += 1
                errors.pop(slot["slot"], None)
                del pending[slot["slot"]]
        for sid in pending:
            log(f"  skipped slot {sid}: {errors.get(sid) or errors.get('request', 'no valid answer')}")
        return list(pending.values())

    batches = [slots[i:i + 6] for i in range(0, len(slots), 6)]
    ex = ThreadPoolExecutor(max_workers=args.workers)
    try:
        left = [s for f in [ex.submit(process, b) for b in batches] for s in f.result()]
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()
    return left


HAND_QA = set("""بس خل دوس تحاتي تشيل انزاد حاب ياخذ تاخذ البايع يخلص تخلص هلا انت خله خلها وياك ويّاك الصبح لين طاف أبشرك ضبط عطاك عساها بتنزل بيوجهك هذي حقتك حقنا جاي وين بيجدد زبط يزبط انقبل بالكثير تقدر نقدر دقايق سنين
كلمني كلمه كلمنا شيك نشيك أشيك بيوصلك بيوصل بيكون بتدفع بنعطيك بنرسل بنحسب بنرد بنساعدك بنضطر بنمدده
بحول أرتبه أرتب نرتب يرتب بيرتب بيتصل بيجي بيرجع بيطلع ترى هالشهر هالأسبوع ماعليه عقبها""".split())


def from_files(paths, lexicon, verbalize, event_rate):
    """Hand-written sentences instead of the LLM. Each JSONL line: {"f": focus, "v": msa|qatari|mixed,
    "e": emotion or null, "s": [sentence, ...]} with numbers written as digits. Same checks, verbalizer,
    lexicon and tags as the LLM path. Returns (rows, problems)."""
    rows, problems, n = [], [], FIRST_ID
    seen = set()
    for path in paths:
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            o = json.loads(line)
            where = f"{path.name}:{ln}"
            display = [lexicon.spell(g._clean(s))[0] for s in o["s"]]
            spoken = [g._clean(verbalize(s)) for s in display]
            text = " ".join(spoken)
            words = text.split()
            latin = g.LATIN_WORD.findall(text)
            bad = []
            if text in seen:
                bad.append("duplicate")
            seen.add(text)
            if g.DIGITS.search(text):
                bad.append("digits left after verbalizing")
            if re.search(r"[<>\[\]*#]", text):
                bad.append("markup")
            if o["f"] == "ebla" and "EBLA" not in latin:
                bad.append("EBLA missing")
            if latin and not g.ARABIC.match(text):
                bad.append("must start in Arabic")
            # hand-written Qatari: also count everyday Gulf words the LLM marker list leaves out
            per = [(st + [t for t in re.findall(r"[ء-ي]+", s) if t in HAND_QA or t[1:] in HAND_QA], wk)
                   for s, (st, wk) in zip(spoken, (g.dialect_markers(s) for s in spoken))]
            strong = [t for s, _ in per for t in s]
            weak = [t for _, w in per for t in w]
            toks = re.findall(r"[ء-ي]+", text)
            other = [w for w in toks if w in g.NON_QATARI or w[1:] in g.NON_QATARI]
            if other:
                bad.append(f"non-Qatari words {other}")
            v = o["v"]
            msa_strong = g.dialect_markers(text)[0]
            if v == "msa" and (msa_strong or any(t in HAND_QA or t[1:] in HAND_QA for t in toks)):
                bad.append(f"Qatari markers in MSA {msa_strong or [t for t in toks if t in HAND_QA or t[1:] in HAND_QA]}")
            if v == "qatari":
                formal = [w for w in toks if w in g.MSA_ONLY or w[1:] in g.MSA_ONLY]
                if formal:
                    bad.append(f"formal MSA words in Qatari {formal}")
                if not strong and not weak:
                    bad.append("Qatari too weak")
            if v == "mixed" and (not strong or not any(not s and not w for s, w in per)):
                bad.append("mixed needs one MSA and one Qatari sentence")
            if bad:
                problems.append(f"{where}: {'; '.join(bad)} :: {' '.join(display)[:90]}")
                continue
            length = "short" if len(words) <= 8 else "long" if len(spoken) >= 3 else "medium"
            slot = {"slot": n, "focus": o["f"], "scenario": o["f"], "arabic_variety": v, "english": bool(latin),
                    "english_style": None, "emotion": o.get("e"), "neutral_content": False,
                    "numbers": bool(g.DIGITS.search(" ".join(display))), "length": length, "required_term": None}
            info = {"qatari_markers": strong + weak, "english_word_count": len(latin)}
            for r in g.build_rows(slot, spoken, display, info, lexicon, [], event_rate, "hand-written"):
                r.update(focus=o["f"], targets=re.findall(r"[\d][\d,.:/%-]*", " ".join(display)), terms=[])
                rows.append(r)
            n += 1
    return rows, problems


FOCUS_AR = {"numbers": "الأرقام والتواريخ والفلوس", "ebla": "EBLA والكلام التقني", "realestate": "التملك والعقارات",
            "places": "الأماكن"}


def review_page(rows, path):
    parts = []
    for focus, title in FOCUS_AR.items():
        rs = [r for r in rows if r.get("focus") == focus]
        parts.append(f"<h2>{html.escape(title)} <small>({len(rs)} جملة)</small></h2><table><tr><th>#</th>"
                     "<th>النص بالأرقام</th><th>اللي الموديل هيتدرب عليه</th><th>اللي هيتبعت للـ bot</th></tr>")
        for r in rs:
            parts.append(f"<tr><td>{r['id']}</td><td>{html.escape(r['text_display'])}</td>"
                         f"<td>{html.escape(r['train_text'])}</td><td>{html.escape(r['teacher_text'])}</td></tr>")
        parts.append("</table>")
    path.write_text(
        "<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>جمل الساعة الإضافية</title><style>"
        "body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1500px;margin:auto;padding:16px;line-height:1.8}"
        "table{border-collapse:collapse;width:100%;margin-bottom:28px}td,th{border:1px solid #ccc;padding:6px 8px;"
        "vertical-align:top;font-size:15px}th{background:#eef4f4;position:sticky;top:0}td:first-child{color:#888;font-size:12px}"
        "small{color:#777;font-weight:normal}</style><h1>جمل الساعة الإضافية</h1>"
        f"<p>{len(rows)} جملة، حوالي {sum(r['word_count'] for r in rows) / g.SPEECH_WPS / 3600:.2f} ساعة كلام.</p>"
        + "".join(parts) + "</html>", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "focus-1h.jsonl")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply every category count (1 = ~1 h).")
    ap.add_argument("--model", default=None, help="Default: $OPENAI_MODEL or gpt-4.1-mini.")
    ap.add_argument("--event-rate", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--numbers-py", type=Path, default=NUMBERS_PY)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from", dest="from_files", type=Path, nargs="+",
                    help="Hand-written JSONL files instead of the LLM (see from_files); rewrites --output.")
    ap.add_argument("--force", action="store_true", help="With --from: drop lines that fail the checks.")
    args = ap.parse_args()

    g.load_dotenv()
    model = args.model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
    lex = g.load_lexicon()
    for kind, table in g.load_lexicon(ROOT / "lexicon-focus.txt").items():
        lex[kind].update(table)
    lexicon = g.Lexicon(lex)
    verbalize = load_numbers(args.numbers_py).verbalize
    if args.from_files:
        rows, problems = from_files(args.from_files, lexicon, verbalize, args.event_rate)
        for p in problems:
            print("PROBLEM", p)
        if problems and not args.force:
            sys.exit(f"{len(problems)} problems; fix them (or --force to drop those lines). Nothing written.")
        args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        review = args.output.with_suffix(".review.html")
        review_page(rows, review)
        words = sum(r["word_count"] for r in rows)
        print(f"{args.output}: {len(rows)} rows, {words} words, ~{words / g.SPEECH_WPS / 3600:.2f} h")
        for key in ("focus", "arabic_variety", "emotion", "length"):
            print(f"  {key}: " + ", ".join(f"{k}={v}" for k, v in Counter(str(r[key]) for r in rows).items()))
        print("  events: " + ", ".join(f"{k}={v}" for k, v in Counter(e for r in rows for e in r["events"]).items()))
        allw = Counter(w for r in rows for w in r["text"].split())
        print("  number words: " + ", ".join(f"{w}={allw[w] + allw['و' + w]}" for w in
                                             ("تسعة", "عشرة", "تسع", "عشر", "تسعين", "تسعمية", "ألف", "مية")))
        print(f"  review: {review}")
        return
    slots = make_slots(args.scale, lexicon, args.seed)
    if args.dry_run:
        for s in slots[::45]:
            print(json.dumps(slot_request(s), ensure_ascii=False))
        print(f"{len(slots)} slots: {dict(Counter(s['focus'] for s in slots))}; "
              f"lengths {dict(Counter(s['length'] for s in slots))}")
        return
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        ap.error("Set OPENAI_API_KEY (environment or .env).")
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731

    settings = {"model": model, "scale": args.scale, "seed": args.seed, "event_rate": args.event_rate,
                "focus": FOCUS_VERSION, "lexicon": hashlib.sha256((ROOT / "lexicon.txt").read_bytes()
                                                                + (ROOT / "lexicon-focus.txt").read_bytes()).hexdigest()[:16]}
    meta = args.output.with_name(args.output.name + ".meta.json")
    existing = g.read_rows(args.output, log=log)
    if existing:
        old = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None
        if old != settings:
            ap.error(f"{args.output} was made with other settings ({old}); use them or a new --output.")
    meta.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    diversity = g.Diversity()
    for r in existing:
        diversity.register(r["text"])
    done = {r["slot"] for r in existing}
    todo = [s for s in slots if s["slot"] not in done]
    if done:
        log(f"resuming: {len(done)} done, {len(todo)} to go")
    writer = g.RowWriter(args.output)
    try:
        for rnd in range(4):
            if not todo:
                break
            if rnd:
                log(f"top-up round {rnd}: {len(todo)} slots")
            todo = run(todo, lambda b: openai_call(b, model, key), lexicon, verbalize, args, model, writer, diversity, log)
    except KeyboardInterrupt:
        writer.close()
        sys.exit("\nInterrupted; run the same command again to continue.")
    writer.close()
    rows = g.read_rows(args.output, log=log)
    rows.sort(key=lambda r: r["id"])
    review = args.output.with_suffix(".review.html")
    review_page(rows, review)
    words = sum(r["word_count"] for r in rows)
    print(f"{args.output}: {len(rows)} rows, ~{words / g.SPEECH_WPS / 3600:.2f} h; {len(todo)} slots still missing")
    print("  focus: " + ", ".join(f"{k}={v}" for k, v in Counter(r["focus"] for r in rows).items()))
    print("  variety: " + ", ".join(f"{k}={v}" for k, v in Counter(r["arabic_variety"] for r in rows).items()))
    print("  events: " + ", ".join(f"{k}={v}" for k, v in Counter(e for r in rows for e in r["events"]).items()))
    allw = Counter(w for r in rows for w in r["text"].split())
    print("  number words: " + ", ".join(f"{w}={allw[w] + allw['و' + w]}" for w in
                                         ("تسعة", "عشرة", "تسعين", "تسعمية", "عشر", "ألف", "آلاف", "مية")))
    lines, total = g.USAGE.report()
    for line in lines:
        print(line)
    print(f"  total ~${total:.3f}   review: {review}")


if __name__ == "__main__":
    main()
