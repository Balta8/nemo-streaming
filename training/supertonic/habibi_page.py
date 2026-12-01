"""Rebuild habibi_test/index.html from the generated wavs (no GPU). Clear Arabic layout, one row = one sentence."""
import html
import json
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "habibi_test")
SENTS = [
    "مرحبا بك، كيف يمكنني مساعدتك اليوم؟",
    "تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع.",
    "هلا والله، الحين أرتب لك الموعد اللي تبيه، وإذا تحتاج شي ثاني خبرني.",
    "يسمح لغير القطريين بتملك العقارات في المناطق التالية: منطقة القصار، والدفنة، وعنيزة، واللؤلؤة، ولوسيل، والخرايج، وجبل ثعيلب.",
    "مناطق التملك الحر في قطر محددة بقرار من الهيئة العامة لتنظيم القطاع العقاري … (فقرة طويلة، حوالي 25 ثانية)",
]
timing = json.load(open(os.path.join(D, "timing.json")))


def au(f):
    return f'<audio controls preload="none" src="{f}"></audio>' if os.path.exists(os.path.join(D, f)) else '<span class="na">—</span>'


def secs(model, ref, i, nfe=32):
    t = next((t for t in timing if t["model"] == model and t["ref"] == ref and t["sent"] == i and t["nfe"] == nfe), None)
    return f'<div class="t">{t["ms"] / 1000:.1f} ث توليد</div>' if t else ""


def cell(f, model=None, ref=None, i=None, nfe=32):
    return f"<td>{au(f)}{secs(model, ref, i, nfe) if model else ''}</td>"


parts = []
parts.append("""<h2>١. صوت الـ bot</h2><p>نفس الجملة بـ 4 طرق. Habibi بياخد تسجيل قصير من الـ bot كمرجع ويقلّده.</p>
<table><tr><th>الجملة</th><th>Supertonic (بتاعنا)</th><th>Habibi فصحى</th><th>Habibi قطري (اللي انت دربته)</th><th>Habibi قطري · أسرع (16 خطوة)</th></tr>""")
for i, s in enumerate(SENTS):
    parts.append(f'<tr><td class="s">{html.escape(s)}</td>{cell(f"supertonic_s{i}.wav")}'
                 f'{cell(f"MSA_bot_neutral_s{i}_n32.wav", "MSA", "bot_neutral", i)}'
                 f'{cell(f"QTR_bot_neutral_s{i}_n32.wav", "QTR", "bot_neutral", i)}'
                 f'{cell(f"QTR_bot_neutral_s{i}_n16.wav", "QTR", "bot_neutral", i, 16)}</tr>')
parts.append("</table>")

parts.append("""<h2>٢. الإحساس من التسجيل المرجعي (من غير tags)</h2><p>اسمع التسجيل المرجعي الأول، وبعدين الناتج: هل الإحساس اتنقل؟</p>
<table><tr><th>التسجيل المرجعي</th><th>الجملة</th><th>Habibi فصحى</th><th>Habibi قطري</th></tr>""")
for ref, label, i in (("bot_happy", "happy 😀", 0), ("bot_happy", "happy 😀", 2), ("bot_sad", "sad 😔", 1), ("bot_sad", "sad 😔", 2)):
    parts.append(f'<tr><td><b>{label}</b><br>{au(f"ref_{ref}.wav")}</td><td class="s">{html.escape(SENTS[i])}</td>'
                 f'{cell(f"MSA_{ref}_s{i}_n32.wav", "MSA", ref, i)}{cell(f"QTR_{ref}_s{i}_n32.wav", "QTR", ref, i)}</tr>')
parts.append("</table>")

parts.append("""<h2>٣. نسخ صوت (Voice cloning) — أهم جزء</h2>
<p>نفس التسجيلات اللي Supertonic فشل يقلّدها. <b>اسمع التسجيل الأصلي الأول</b>، وبعدين الجمل: هل ده نفس الشخص؟</p>""")
for ref, label in (("clartts_male", "راجل — كتاب صوتي (ClArTTS)، 15 ثانية"), ("fleurs_female", "ست — تسجيل عادي (FLEURS)، 10 ثواني")):
    parts.append(f'<div class="ref"><b>التسجيل الأصلي: {label}</b><br>{au(f"ref_{ref}.wav")}</div>'
                 '<table><tr><th>الجملة</th><th>Habibi فصحى</th><th>Habibi قطري</th></tr>')
    for i in (0, 2, 4):
        parts.append(f'<tr><td class="s">{html.escape(SENTS[i])}</td>{cell(f"MSA_{ref}_s{i}_n32.wav", "MSA", ref, i)}'
                     f'{cell(f"QTR_{ref}_s{i}_n32.wav", "QTR", ref, i)}</tr>')
    parts.append("</table>")

parts.append('<h2>٤. السرعة (GPU A10G)</h2><table><tr><th>الموديل</th><th>جملة قصيرة</th><th>متوسط الـ RTF</th></tr>'
             '<tr><td>Supertonic (بتاعنا)</td><td>حوالي 0.2 ثانية</td><td>حوالي 0.03–0.05</td></tr>')
for model, name in (("MSA", "Habibi فصحى"), ("QTR", "Habibi قطري")):
    for nfe in (32, 16):
        ts = [t for t in timing if t["model"] == model and t["nfe"] == nfe]
        short = next((t["ms"] for t in ts if t["ref"] == "bot_neutral" and t["sent"] == 0), None)
        if ts:
            parts.append(f"<tr><td>{name} · {nfe} خطوة</td><td>{short / 1000:.2f} ثانية</td>"
                         f"<td>{sum(t['rtf'] for t in ts) / len(ts):.2f}</td></tr>")
parts.append("</table>")

page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Habibi مقابل Supertonic</title><style>"
        "body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1300px;margin:auto;padding:16px;line-height:1.7}"
        "table{border-collapse:collapse;width:100%;margin:8px 0 28px;table-layout:fixed}td,th{border:1px solid #ccc;padding:8px;"
        "vertical-align:top;font-size:14px}th{background:#f3f5f5}td.s{font-size:15px}audio{width:100%}.t{font-size:12px;color:#777}"
        ".ref{background:#eef6f6;border:1px solid #cde;padding:10px;margin:10px 0;border-radius:8px}.ref audio{max-width:420px}"
        "h2{margin-top:34px}.na{color:#aaa}</style><h1>Habibi (F5-TTS) مقابل Supertonic</h1>" + "".join(parts) + "</html>")
open(os.path.join(D, "index.html"), "w", encoding="utf-8").write(page)
print("ok", os.path.join(D, "index.html"))
