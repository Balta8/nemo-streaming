"""Numbers to Arabic words, so the TTS model (which never saw digits) can read them.

    verbalize(text) handles, in this order:
      dates        2026-06-10, 10/06/2026          -> العاشر من يونيو ألفين وستة وعشرين
      times        14:30                           -> أربعة عشر ونص   (H + "ونص" / "وربع" / "و<M> دقيقة")
      list markers "3- " or "3) " or "3. " at a line start -> "ثلاثة، "
      phone / ids  7+ digits, or a leading zero    -> digit by digit: صفر خمسة خمسة ...
      percent      15% / 15٪                       -> خمسة عشر بالمية
      decimals     3.5                             -> ثلاثة فاصلة خمسة
      ranges       5-10                            -> خمسة إلى عشرة
      integers     everything else                 -> words (up to billions)

Spelling follows how the words are said (مية, ميتين, ثلاثمية ...): the model reads letters, so spelling = sound.
Gender agreement with the counted noun is not attempted (the plain counting form is used), which is how
numbers are commonly read aloud.
"""

import re

_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
UNITS = ["صفر", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة"]
TEENS = {11: "أحد عشر", 12: "اثنا عشر"}
TENS = ["", "عشرة", "عشرين", "ثلاثين", "أربعين", "خمسين", "ستين", "سبعين", "ثمانين", "تسعين"]
HUNDREDS = ["", "مية", "ميتين", "ثلاثمية", "أربعمية", "خمسمية", "ستمية", "سبعمية", "ثمانمية", "تسعمية"]
SCALES = [(10 ** 9, ("مليار", "مليارين", "مليارات")), (10 ** 6, ("مليون", "مليونين", "ملايين")),
          (10 ** 3, ("ألف", "ألفين", "آلاف"))]
MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]
ORD = ["", "الأول", "الثاني", "الثالث", "الرابع", "الخامس", "السادس", "السابع", "الثامن", "التاسع", "العاشر"]
ORD_UNITS = ["", "الحادي", "الثاني", "الثالث", "الرابع", "الخامس", "السادس", "السابع", "الثامن", "التاسع"]


def _below_100(n: int) -> str:
    if n <= 10:
        return UNITS[n]
    if n < 20:
        return TEENS.get(n, f"{UNITS[n - 10]} عشر")
    t, u = divmod(n, 10)
    return f"{UNITS[u]} و{TENS[t]}" if u else TENS[t]


def _below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = [p for p in (HUNDREDS[h], _below_100(r) if r else "") if p]
    return " و".join(parts)


def cardinal(n: int) -> str:
    if n == 0:
        return UNITS[0]
    if n < 0:
        return "سالب " + cardinal(-n)
    parts = []
    for scale, (one, two, plural) in SCALES:
        q, n = divmod(n, scale)
        if not q:
            continue
        if q == 1:
            parts.append(one)
        elif q == 2:
            parts.append(two)
        elif q <= 10:
            parts.append(f"{_below_1000(q)} {plural}")
        else:
            parts.append(f"{cardinal(q)} {one}")
    if n:
        parts.append(_below_1000(n))
    return " و".join(parts)


def ordinal_day(d: int) -> str:
    if d <= 10:
        return ORD[d]
    if d < 20:
        return f"{'الحادي' if d == 11 else ORD[d - 10]} عشر"
    t, u = divmod(d, 10)
    tens = "ال" + TENS[t]
    return f"{ORD_UNITS[u]} و{tens}" if u else tens


def digits(s: str) -> str:
    return " ".join(UNITS[int(c)] for c in s)


def _date(y: int, m: int, d: int):
    if 1 <= m <= 12 and 1 <= d <= 31:
        return f"{ordinal_day(d)} من {MONTHS[m - 1]} {cardinal(y)}"
    return None


def _time(h: int, m: int) -> str:
    base = cardinal(h)
    if m == 0:
        return base
    if m == 30:
        return base + " ونص"
    if m == 15:
        return base + " وربع"
    return f"{base} و{cardinal(m)} دقيقة"


def _int(s: str) -> str:
    if len(s) >= 7 or (len(s) > 1 and s.startswith("0")):
        return digits(s)                                    # phone numbers, order ids: read digit by digit
    return cardinal(int(s))


def verbalize(text: str) -> str:
    t = text.translate(_TRANS).replace("٫", ".").replace("٬", ",")
    t = re.sub(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])",    # 1,250,000: a written amount, never digit by digit
               lambda m: cardinal(int(m[0].replace(",", ""))), t)

    def iso(m):
        return _date(int(m[1]), int(m[2]), int(m[3])) or m[0]

    def dmy(m):
        return _date(int(m[3]), int(m[2]), int(m[1])) or m[0]

    t = re.sub(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)", iso, t)
    t = re.sub(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)", dmy, t)
    t = re.sub(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])", lambda m: _time(int(m[1]), int(m[2])), t)
    t = re.sub(r"(?m)^(\s*)(\d{1,3})\s*[-.)]\s+", lambda m: f"{m[1]}{cardinal(int(m[2]))}، ", t)
    t = re.sub(r"(?<![\d.])(\d+)(?:\.(\d+))?\s*[%٪]", lambda m: (
        _int(m[1]) + (f" فاصلة {_int(m[2])}" if m[2] else "") + " بالمية"), t)
    t = re.sub(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])", lambda m: f"{_int(m[1])} فاصلة {_int(m[2])}", t)
    t = re.sub(r"(?<![\d-])(\d{1,6})\s*[-–]\s*(\d{1,6})(?![\d-])", lambda m: f"{_int(m[1])} إلى {_int(m[2])}", t)
    t = re.sub(r"\d+", lambda m: _int(m[0]), t)
    return t
