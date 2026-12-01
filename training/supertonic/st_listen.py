"""Listening page for an encoder run saved with --save-all.

Pulls eval wavs for the chosen steps from /vol/runs/<run>/eval_wavs, plus the EVAL lines from log.txt,
and writes ./listen_<run>/index.html: original | before (blue-codec) | v1 | <run> @ each step.
Original / before / v1 come from ./roundtrip_audio (st_roundtrip.py).

Run:  modal run st_listen.py --run enc_distill_v2 --steps 5000,15000,30000
"""
import modal

app = modal.App("supertonic-ar-listen")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"


@app.function(volumes={V: vol}, timeout=600)
def fetch(run: str, steps: list):
    import glob
    import json
    import os

    d = f"{V}/runs/{run}"
    evals = [json.loads(l.split("EVAL ", 1)[1]) for l in open(f"{d}/log.txt", encoding="utf-8") if l.startswith("EVAL ")]
    files = {}
    for s in steps:
        for p in glob.glob(f"{d}/eval_wavs/*_step{s}.wav"):
            files[os.path.basename(p)] = open(p, "rb").read()
    return evals, files


@app.local_entrypoint()
def main(run: str = "enc_distill_v2", steps: str = "5000,15000,30000"):
    import html
    import json
    import os
    import shutil

    here = os.path.dirname(os.path.abspath(__file__))
    rt = os.path.join(here, "roundtrip_audio")
    step_list = [int(s) for s in steps.split(",")]
    evals, files = fetch.remote(run, step_list)
    out = os.path.join(here, f"listen_{run}")
    os.makedirs(out, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(out, k), "wb").write(v)
    results = json.load(open(os.path.join(rt, "results.json"), encoding="utf-8"))
    for r in results:
        for t in ("orig", "before", "after"):
            shutil.copy(os.path.join(rt, f"{r['name']}_{t}.wav"), os.path.join(out, f"{r['name']}_{t}.wav"))

    keys = ["step", "fm_ratio", "real_clartts", "real_fleurs", "real_bot", "real_mean", "human_melL1"]
    trows = "".join("<tr>" + "".join(f"<td>{e.get(k, ''):.3f}</td>" if isinstance(e.get(k), float)
                                      else f"<td>{e.get(k, '')}</td>" for k in keys) + "</tr>" for e in evals)
    table = f"<table><tr>{''.join(f'<th>{k}</th>' for k in keys)}</tr>{trows}</table>"
    cols = [("orig", "original"), ("before", "before (blue-codec)"), ("after", "v1")] + \
           [(f"step{s}", f"{run} @ {s}") for s in step_list]
    groups = {"clartts": "ClArTTS — classical Arabic, studio, 1 speaker",
              "fleurs": "FLEURS ar_eg — read MSA, many speakers, 16 kHz",
              "bot": "Instinct bot clips (held out from training)"}
    body = []
    for g, title in groups.items():
        body.append(f"<h2>{html.escape(title)}</h2>")
        for r in [r for r in results if r["name"].startswith(g)]:
            n = r["name"]
            head = "".join(f"<th>{html.escape(c)}</th>" for _, c in cols)
            cells = "".join(f'<td><audio controls preload="none" src="{n}_{t}.wav"></audio></td>' for t, _ in cols)
            body.append(f'<table><tr><th colspan="{len(cols)}">{n} · {r["sec"]}s</th></tr><tr>{head}</tr>'
                        f'<tr>{cells}</tr><tr><td colspan="{len(cols)}" dir="rtl">{html.escape(r["text"])}</td></tr></table>')
    page = ("<!doctype html><meta charset='utf-8'><title>Encoder listening test</title>"
            "<style>body{font-family:sans-serif;max-width:1400px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;margin:10px 0;width:100%}td,th{border:1px solid #ccc;padding:5px;"
            "text-align:center;font-size:13px}audio{width:100%;min-width:150px}</style>"
            f"<h1>Encoder listening test — {html.escape(run)}</h1>"
            "<p>Each clip: original → encoder → official Supertonic vocoder. fm_ratio → 1.0 = latents look like "
            "Supertonic's own; real_* = mel L1 on these clips (lower = closer).</p>" + table + "".join(body))
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {out}\\index.html")
