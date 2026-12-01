"""Listening page for a fine-tune run (st_ft.py): per text, stock model (step 0, M1 voice) vs each checkpoint,
plus the real ClArTTS recording for held-out texts. Writes ./listen_<run>/index.html.

Run:  modal run st_listen_ft.py --run ft_pilot_clartts --steps 0,1000,3000,5000
"""
import modal

app = modal.App("supertonic-ar-listen-ft")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"


@app.function(volumes={V: vol}, timeout=600)
def fetch(run: str, steps: list):
    import glob
    import json
    import os

    d = f"{V}/runs/{run}"
    evals = [json.loads(l.split("EVAL ", 1)[1]) for l in open(f"{d}/log.txt", encoding="utf-8") if l.startswith("EVAL ")]
    texts = json.load(open(f"{d}/samples/texts.json", encoding="utf-8"))
    files = {}
    for p in glob.glob(f"{d}/samples/*.wav"):
        b = os.path.basename(p)
        if b.startswith("ref_") or any(b.startswith(f"step{s}_") for s in steps):
            files[b] = open(p, "rb").read()
    return evals, texts, files


@app.local_entrypoint()
def main(run: str = "ft_pilot_clartts", steps: str = "0,1000,3000,5000"):
    import html
    import os

    step_list = [int(s) for s in steps.split(",")]
    evals, texts, files = fetch.remote(run, step_list)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"listen_{run}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    trows = "".join(f"<tr><td>{e['step']}</td><td>{e['val_fm']:.4f}</td><td>{e['dur_err'] * 100:.1f}%</td></tr>"
                    for e in evals)
    table = f"<table><tr><th>step</th><th>val FM loss</th><th>duration error</th></tr>{trows}</table>"
    body = []
    for k, text in enumerate(texts):
        cols = ([("ref", "real recording (ClArTTS)")] if f"ref_s{k}.wav" in files else []) + \
               [(f"step{s}", "stock Supertonic (M1)" if s == 0 else f"fine-tuned @ {s}") for s in step_list]
        src = lambda t: f"ref_s{k}.wav" if t == "ref" else f"{t}_s{k}.wav"  # noqa: E731
        head = "".join(f"<th>{html.escape(c)}</th>" for _, c in cols)
        cells = "".join(f'<td><audio controls preload="none" src="{src(t)}"></audio></td>' for t, _ in cols)
        kind = "held-out ClArTTS text" if k < 4 else "modern MSA (not in training style)"
        body.append(f'<table><tr><th colspan="{len(cols)}" dir="rtl">{html.escape(text)}</th></tr>'
                    f'<tr><td colspan="{len(cols)}">{kind}</td></tr><tr>{head}</tr><tr>{cells}</tr></table>')
    page = ("<!doctype html><meta charset='utf-8'><title>Arabic fine-tune pilot</title>"
            "<style>body{font-family:sans-serif;max-width:1300px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;margin:10px 0;width:100%}td,th{border:1px solid #ccc;padding:5px;"
            "text-align:center;font-size:13px}audio{width:100%;min-width:150px}</style>"
            f"<h1>Arabic fine-tune pilot — {html.escape(run)}</h1>"
            "<p>Listen for pronunciation, naturalness, and noise. All decoded with the official vocoder.</p>"
            + table + "".join(body))
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
