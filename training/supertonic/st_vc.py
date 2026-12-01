"""Voice-conversion test: turn bot clips into a new voice (Abdullah, ElevenLabs, ~6 min) with Seed-VC.

Idea: convert the 10 h bot dataset to a new speaker's timbre while keeping the bot's words, pacing, emotions and
events, then fine-tune Supertonic on it -> a new voice profile at bot quality from minutes of target audio.

Variants on 12 varied held-out bot clips:
  A  Seed-VC v1 zero-shot (seed-uvit-whisper-small-wavenet, 22.05 kHz), 25 s reference
  B  Seed-VC v1 fine-tuned on the target minutes (train.py, ~1000 steps), same 22.05 kHz model
  C  Seed-VC 44.1 kHz model (whisper-base + BigVGAN, f0-conditioned) with auto pitch adjust, zero-shot
     (Supertonic trains at 44.1 kHz; 22 kHz outputs lose the top octave)
Seed-VC is GPL-3.0; it is only used offline to make training data, not shipped.

Run:  modal run st_vc.py      -> ./vc_test/index.html
"""
import modal

app = modal.App("vc-test")
vol = modal.Volume.from_name("supertonic-ar")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .run_commands("git clone https://github.com/Plachtaa/seed-vc.git /seed-vc")
    .run_commands("cd /seed-vc && pip install -r requirements.txt")
    .pip_install("soundfile", "librosa")
    .pip_install("protobuf>=5.29,<7")          # seed-vc pins an old protobuf that breaks the Modal client in-container
    .env({"HF_HOME": "/vol/hf_cache_seedvc"})
)
PICK = [(None, ()), (None, ("short-pause",)), ("happy", ("laugh",)), ("happy", ()), ("sad", ("crying",)), ("sad", ("sigh",)),
        ("calm", ("whispering",)), ("calm", ()), ("angry", ()), ("angry", ("breath",)), (None, ("gasp",)), (None, ("cough",))]


@app.function(image=image, gpu="A100-80GB", volumes={"/vol": vol}, timeout=3 * 3600, memory=65536)
def run(steps: int = 1000, target: str = "abdullah", variants: str = "A,C,B"):
    import glob
    import io
    import os
    import subprocess
    import time

    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    os.chdir("/seed-vc")
    # ── target speaker: split the mp3s at pauses into 3–15 s pieces ──
    ds, pieces = "/tmp/target_ds", []
    os.makedirs(ds, exist_ok=True)
    total = 0.0
    for p in sorted(f for ext in ("mp3", "wav", "flac") for f in glob.glob(f"/vol/vc/{target}/*.{ext}")):
        y, sr = librosa.load(p, sr=44100, mono=True)
        cur, cur_len = [], 0
        for a, b in librosa.effects.split(y, top_db=35, frame_length=2048, hop_length=512):
            seg = y[a:b]
            cur.append(seg); cur.append(np.zeros(int(0.15 * sr), np.float32)); cur_len += len(seg)
            if cur_len > 8 * sr:
                pieces.append(np.concatenate(cur)); cur, cur_len = [], 0
        if cur_len > 1.5 * sr:          # short clips (company recordings are 2–12 s each) must not be dropped
            pieces.append(np.concatenate(cur))
    for i, seg in enumerate(pieces):
        sf.write(f"{ds}/t{i:03d}.wav", seg, 44100)
        total += len(seg) / 44100
    ref = np.concatenate(pieces)[: 25 * 44100]
    sf.write("/tmp/ref.wav", ref, 44100)
    print(f"target: {len(pieces)} pieces, {total / 60:.1f} min", flush=True)

    # ── source: varied held-out bot clips ──
    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    pool = recs[-64:] + recs[:-64]
    src, used = [], set()
    for emo, evs in PICK:
        r = next((r for r in pool if r["id"] not in used and r.get("emotion") == emo and all(e in (r.get("events") or []) for e in evs)
                  and 3 <= r["sec"] <= 14), None)
        if r:
            used.add(r["id"])
            path = f"/tmp/src_{len(src):02d}.wav"
            sf.write(path, r["wav"].astype(np.float32) / 32767, 44100)
            src.append((path, r["text"], emo, evs))
    print(f"sources: {len(src)}", flush=True)

    def infer(script_args, tag):
        out = f"/tmp/out_{tag}"
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        for path, *_ in src:
            p = subprocess.run(["python", *script_args, "--source", path, "--target", "/tmp/ref.wav", "--output", out],
                               capture_output=True, text=True)
            if p.returncode:
                print(f"{tag} FAILED on {path}:", p.stderr[-2500:], flush=True)
                break
        took = time.time() - t0
        got = {}
        for i, (path, *_r) in enumerate(src):
            base = os.path.basename(path)[:-4]
            cand = [f for f in glob.glob(f"{out}/*.wav") if base in os.path.basename(f)]
            if cand:
                # Seed-VC puts a ~50 ms burst at the start ("tak tak"): mute 70 ms + 25 ms fade-in
                y, sr = sf.read(cand[0], dtype="float32")
                a, f = int(0.07 * sr), int(0.025 * sr)
                y[:a] = 0
                y[a:a + f] *= np.linspace(0, 1, f, dtype=np.float32)
                buf = io.BytesIO()
                sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
                got[i] = buf.getvalue()
        print(f"{tag}: {len(got)} files in {took:.0f}s", flush=True)
        return got, took

    common = ["--diffusion-steps", "30", "--length-adjust", "1.0", "--inference-cfg-rate", "0.7", "--fp16", "True"]
    results, timings = {}, {}
    want = set(variants.split(","))
    if "A" in want:
        results["A"], timings["A"] = infer(["inference.py", *common, "--f0-condition", "False", "--auto-f0-adjust", "False"], "A")
    if "C" in want:
        results["C"], timings["C"] = infer(["inference.py", *common, "--f0-condition", "True", "--auto-f0-adjust", "True",
                                            "--semi-tone-shift", "0"], "C")
    ck = cfgs = None
    if "B" in want:
        cfg = "./configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
        t0 = time.time()
        tr = subprocess.run(["python", "train.py", "--config", cfg, "--dataset-dir", ds, "--run-name", target, "--batch-size", "4",
                             "--max-steps", str(steps), "--max-epochs", "1000", "--save-every", str(steps), "--num-workers", "0"],
                            capture_output=True, text=True)
        timings["train"] = time.time() - t0
        print("train tail:", tr.stdout[-800:], tr.stderr[-1500:], flush=True)
        ck = glob.glob(f"./runs/{target}/ft_model.pth") or sorted(glob.glob(f"./runs/{target}/*.pth"))
        cfgs = glob.glob(f"./runs/{target}/*.yml")
        if ck and cfgs:      # keep the fine-tuned VC model for the full conversion later
            os.makedirs(f"/vol/vc_models/{target}", exist_ok=True)
            subprocess.run(["cp", ck[-1], cfgs[0], f"/vol/vc_models/{target}/"], check=True)
            vol.commit()
    if ck and cfgs:
        results["B"], timings["B"] = infer(["inference.py", *common, "--f0-condition", "False", "--auto-f0-adjust", "False",
                                            "--checkpoint", ck[-1], "--config", cfgs[0]], "B")
    files = {"ref.wav": open("/tmp/ref.wav", "rb").read()}
    meta = []
    for i, (path, text, emo, evs) in enumerate(src):
        files[f"src{i}.wav"] = open(path, "rb").read()
        for k, got in results.items():
            if i in got:
                files[f"{k}{i}.wav"] = got[i]
        meta.append(dict(i=i, text=text, emotion=emo, events=list(evs)))
    return files, meta, timings, total


@app.local_entrypoint()
def main(steps: int = 1000, target: str = "abdullah", variants: str = "A,C,B", label: str = "عبدالله"):
    import html
    import json
    import os

    files, meta, timings, total = run.remote(steps, target, variants)
    here = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(here, "vc_test" if target == "abdullah" else f"vc_test_{target}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    json.dump({"timings": timings, "target_min": total / 60, "meta": meta}, open(os.path.join(d, "report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    au = lambda f: f'<audio controls preload="none" src="{f}"></audio>' if os.path.exists(os.path.join(d, f)) else "—"  # noqa: E731
    names = {"A": "A · zero-shot (22 kHz)", "B": f"B · متدرب على صوت {label} (22 kHz)", "C": "C · 44 kHz"}
    cols = [k for k in ("A", "B", "C") if k in variants.split(",")]
    rows = []
    for m in meta:
        i = m["i"]
        lab = " · ".join([m["emotion"] or "بدون إحساس"] + m["events"])
        rows.append(f'<tr><td class="s"><b>{html.escape(lab)}</b><br>{html.escape(m["text"][:160])}</td><td>{au(f"src{i}.wav")}</td>'
                    + "".join(f"<td>{au(f'{k}{i}.wav')}</td>" for k in cols) + "</tr>")
    t = {k: round(v) for k, v in timings.items()}
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Voice conversion test</title><style>"
            "body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1400px;margin:auto;padding:16px;line-height:1.7}"
            "table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #ccc;padding:8px;vertical-align:top;font-size:14px}"
            "th{background:#f3f5f5}audio{width:100%}.ref{background:#eef6f6;border:1px solid #cde;padding:10px;margin:10px 0;border-radius:8px}"
            f".ref audio{{max-width:420px}}</style><h1>تحويل صوت الـ bot لصوت {html.escape(label)}</h1>"
            f'<div class="ref"><b>صوت {html.escape(label)} (المرجع، {total / 60:.1f} دقيقة متاحة):</b><br>{au("ref.wav")}</div>'
            f"<p>كل سطر: تسجيل حقيقي من الـ bot، وجنبه نفس التسجيل متحوّل لصوت {html.escape(label)}. المفروض الكلام والإيقاع والإحساس يفضلوا زي ما هم، والصوت بس يتغير.</p>"
            "<table><tr><th>الكلام</th><th>الأصلي (الـ bot)</th>" + "".join(f"<th>{names[k]}</th>" for k in cols) + "</tr>"
            + "".join(rows) + "</table>"
            f"<p>الوقت: {json.dumps(t)} ثانية (لـ {len(meta)} تسجيل)</p></html>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(json.dumps(t), "->", os.path.join(d, "index.html"))


# ───────────── round 2: variants aimed at mispronunciation (أبشر -> عبشر, بالتحديد -> بالتعديد) and quality ─────────────
VARIANTS = {
    "Bd50": "B + 50 diffusion steps, cfg 0.5",
    "F44": "44 kHz fine-tuned",
    "V2": "V2 zero-shot",
    "V2ft": "V2 fine-tuned",
    # round 3: the F44 model (user's pick) had echo/robotic sound; auto-f0-adjust doubled the pitch on some clips
    "F44a": "F44 · pitch adjust off · 50 steps · cfg 0.7",
    "F44b": "F44 · pitch adjust off · 50 steps · cfg 0.4",
    "F44c": "F44 · pitch adjust on · 50 steps · cfg 0.4",
    "F44d": "F44 · pitch adjust off · +3 semitones · 50 steps · cfg 0.7",
    "F44L": "F44 trained 2500 steps · pitch adjust off · 50 steps · cfg 0.7",
}
# (diffusion steps, cfg rate, auto-f0-adjust, semitone shift)
F44_PRESETS = {"F44a": (50, 0.7, "False", 0), "F44b": (50, 0.4, "False", 0), "F44c": (50, 0.4, "True", 0),
               "F44d": (50, 0.7, "False", 3), "F44L": (50, 0.7, "False", 0)}


def _prep(target, want_src=True):
    """Target pieces -> /tmp/target_ds + /tmp/ref.wav; the same 12 bot source clips as round 1."""
    import glob
    import os

    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    ds, pieces = "/tmp/target_ds", []
    os.makedirs(ds, exist_ok=True)
    for p in sorted(f for ext in ("mp3", "wav", "flac") for f in glob.glob(f"/vol/vc/{target}/*.{ext}")):
        y, sr = librosa.load(p, sr=44100, mono=True)
        cur, cur_len = [], 0
        for a, b in librosa.effects.split(y, top_db=35, frame_length=2048, hop_length=512):
            cur.append(y[a:b])
            cur.append(np.zeros(int(0.15 * sr), np.float32))
            cur_len += b - a
            if cur_len > 8 * sr:
                pieces.append(np.concatenate(cur))
                cur, cur_len = [], 0
        if cur_len > 1.5 * sr:
            pieces.append(np.concatenate(cur))
    for i, seg in enumerate(pieces):
        sf.write(f"{ds}/t{i:03d}.wav", seg, 44100)
    sf.write("/tmp/ref.wav", np.concatenate(pieces)[: 25 * 44100], 44100)
    if not want_src:
        return ds, []
    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    pool = recs[-64:] + recs[:-64]
    src, used = [], set()
    for emo, evs in PICK:
        r = next((r for r in pool if r["id"] not in used and r.get("emotion") == emo and all(e in (r.get("events") or []) for e in evs)
                  and 3 <= r["sec"] <= 14), None)
        if r:
            used.add(r["id"])
            path = f"/tmp/src_{len(src):02d}.wav"
            sf.write(path, r["wav"].astype(np.float32) / 32767, 44100)
            src.append((path, r["text"], emo, evs))
    return ds, src


def _convert(cmd, src, tag):
    """Run a Seed-VC inference script per source clip; mute the onset burst; return {f'{tag}{i}.wav': bytes}."""
    import glob
    import io
    import os
    import subprocess
    import time

    import numpy as np
    import soundfile as sf

    out = f"/tmp/out_{tag}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for path, *_ in src:
        p = subprocess.run([*cmd, "--source", path, "--target", "/tmp/ref.wav", "--output", out], capture_output=True, text=True)
        if p.returncode:
            print(f"{tag} FAILED on {path}:", p.stderr[-2500:], flush=True)
            break
    got = {}
    for i, (path, *_r) in enumerate(src):
        base = os.path.basename(path)[:-4]
        cand = [f for f in glob.glob(f"{out}/*.wav") if base in os.path.basename(f)]
        if cand:
            y, sr = sf.read(cand[0], dtype="float32")
            a, f = int(0.07 * sr), int(0.025 * sr)
            y[:a] = 0
            y[a:a + f] *= np.linspace(0, 1, f, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
            got[f"{tag}{i}.wav"] = buf.getvalue()
    took = time.time() - t0
    print(f"{tag}: {len(got)} files in {took:.0f}s", flush=True)
    return got, took


def _train(cmd, tag):
    import subprocess
    import time

    t0 = time.time()
    tr = subprocess.run(cmd, capture_output=True, text=True)
    print(f"{tag} train tail:", tr.stdout[-600:], tr.stderr[-1500:], flush=True)
    return time.time() - t0


@app.function(image=image, gpu="A100-80GB", volumes={"/vol": vol}, timeout=3 * 3600, memory=65536)
def variant(kind: str, target: str = "company", steps: int = 1000):
    import glob
    import os
    import shutil

    os.chdir("/seed-vc")
    ds, src = _prep(target)
    t = {}
    v1 = ["--length-adjust", "1.0", "--fp16", "True"]
    v2 = ["--diffusion-steps", "30", "--length-adjust", "1.0", "--intelligibility-cfg-rate", "0.7",
          "--similarity-cfg-rate", "0.7", "--convert-style", "false"]

    def keep(files, name):
        os.makedirs(f"/vol/vc_models/{name}", exist_ok=True)
        for f in files:
            shutil.copy(f, f"/vol/vc_models/{name}/")
        vol.commit()

    if kind == "Bd50":
        mdir = f"/vol/vc_models/{target}"
        ck, cf = sorted(glob.glob(f"{mdir}/*.pth"))[-1], glob.glob(f"{mdir}/*.yml")[0]
        got, t["conv"] = _convert(["python", "inference.py", *v1, "--diffusion-steps", "50", "--inference-cfg-rate", "0.5",
                                   "--f0-condition", "False", "--auto-f0-adjust", "False", "--checkpoint", ck, "--config", cf],
                                  src, kind)
    elif kind == "F44":
        run = f"{target}_44k"
        t["train"] = _train(["python", "train.py", "--config", "./configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
                             "--dataset-dir", ds, "--run-name", run, "--batch-size", "4", "--max-steps", str(steps),
                             "--max-epochs", "1000", "--save-every", str(steps), "--num-workers", "0"], kind)
        ck = glob.glob(f"./runs/{run}/ft_model.pth") or sorted(glob.glob(f"./runs/{run}/*.pth"))
        cf = glob.glob(f"./runs/{run}/*.yml")
        if not ck or not cf:
            return {}, t
        keep([ck[-1], cf[0]], run)
        got, t["conv"] = _convert(["python", "inference.py", *v1, "--diffusion-steps", "30", "--inference-cfg-rate", "0.7",
                                   "--f0-condition", "True", "--auto-f0-adjust", "True", "--semi-tone-shift", "0",
                                   "--checkpoint", ck[-1], "--config", cf[0]], src, kind)
    elif kind in F44_PRESETS:
        steps_d, cfg_r, adj, semi = F44_PRESETS[kind]
        if kind == "F44L":         # longer fine-tune of the same 44 kHz model
            run = f"{target}_44k_long"
            t["train"] = _train(["python", "train.py", "--config", "./configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
                                 "--dataset-dir", ds, "--run-name", run, "--batch-size", "4", "--max-steps", "2500",
                                 "--max-epochs", "1000", "--save-every", "2500", "--num-workers", "0"], kind)
            ck = glob.glob(f"./runs/{run}/ft_model.pth") or sorted(glob.glob(f"./runs/{run}/*.pth"))
            cf = glob.glob(f"./runs/{run}/*.yml")
            if not ck or not cf:
                return {}, t
            keep([ck[-1], cf[0]], run)
            ck, cf = ck[-1], cf[0]
        else:
            mdir = f"/vol/vc_models/{target}_44k"
            ck, cf = sorted(glob.glob(f"{mdir}/*.pth"))[-1], glob.glob(f"{mdir}/*.yml")[0]
        got, t["conv"] = _convert(["python", "inference.py", *v1, "--diffusion-steps", str(steps_d), "--inference-cfg-rate",
                                   str(cfg_r), "--f0-condition", "True", "--auto-f0-adjust", adj, "--semi-tone-shift", str(semi),
                                   "--checkpoint", ck, "--config", cf], src, kind)
    elif kind == "V2":
        got, t["conv"] = _convert(["python", "inference_v2.py", *v2], src, kind)
    elif kind == "V2ft":
        run = f"{target}_v2"
        # a last batch of 1 crashes BatchNorm ("Expected more than 1 value per channel"): drop incomplete batches
        import subprocess
        wrap = ("\nimport torch.utils.data as _tud\n_DL0 = _tud.DataLoader\n"
                "def DataLoader(*a, **k):\n    k.setdefault('drop_last', True)\n    return _DL0(*a, **k)\n")
        for f in subprocess.run("grep -rl 'DataLoader(' --include=*.py .", shell=True, capture_output=True, text=True).stdout.split():
            lines = open(f, encoding="utf-8").read().split("\n")
            if "_DL0" in "\n".join(lines) or "drop_last" in "\n".join(lines):
                continue
            last_imp = max(i for i, l in enumerate(lines[:60]) if l.startswith(("import ", "from ")))
            lines.insert(last_imp + 1, wrap)
            open(f, "w", encoding="utf-8").write("\n".join(lines))
            print("patched drop_last in", f, flush=True)
        t["train"] = _train(["accelerate", "launch", "train_v2.py", "--dataset-dir", ds, "--run-name", run, "--batch-size", "8",
                             "--max-steps", str(steps), "--max-epochs", "1000", "--save-every", str(steps), "--num-workers", "0",
                             "--train-cfm"], kind)
        ck = sorted(glob.glob(f"./runs/{run}/**/*.pth", recursive=True) + glob.glob(f"./runs/{run}/**/*.safetensors", recursive=True),
                    key=os.path.getmtime)
        print("V2 checkpoints:", ck, flush=True)
        if not ck:
            return {}, t
        keep([ck[-1]], run)
        got, t["conv"] = _convert(["python", "inference_v2.py", *v2, "--cfm-checkpoint-path", ck[-1]], src, kind)
    else:
        raise ValueError(kind)
    return got, t


@app.local_entrypoint()
def round2(target: str = "company", label: str = "الشركة", kinds: str = "Bd50,F44,V2,V2ft", page: str = "round2"):
    import html
    import json
    import os

    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"vc_test_{target}")
    ks = kinds.split(",")
    page_name = page
    rep = os.path.join(d, "round2_timings.json")
    timings = json.load(open(rep, encoding="utf-8")) if os.path.exists(rep) else {}
    todo = [k for k in ks if not os.path.exists(os.path.join(d, f"{k}0.wav"))]   # variants already on disk are kept
    for k, res in zip(todo, variant.starmap([(k, target) for k in todo], return_exceptions=True)):
        if isinstance(res, Exception):
            timings[k] = f"failed: {str(res)[:200]}"
            print(k, "FAILED", res, flush=True)
            continue
        got, t = res
        for name, data in got.items():
            open(os.path.join(d, name), "wb").write(data)
        timings[k] = {a: round(b) for a, b in t.items()}
    json.dump(timings, open(rep, "w", encoding="utf-8"), ensure_ascii=False)
    meta = json.load(open(os.path.join(d, "report.json"), encoding="utf-8"))["meta"]
    au = lambda f: f'<audio controls preload="none" src="{f}"></audio>' if os.path.exists(os.path.join(d, f)) else "—"  # noqa: E731
    cols = [("B", "B · الأول (اللي سمعته)")] + [(k, f"{k} · {VARIANTS[k]}") for k in ks]
    rows = []
    for m in meta:
        i = m["i"]
        lab = " · ".join([m["emotion"] or "بدون إحساس"] + m["events"])
        rows.append(f'<tr><td class="s"><b>{html.escape(lab)}</b><br>{html.escape(m["text"][:160])}</td><td>{au(f"src{i}.wav")}</td>'
                    + "".join(f"<td>{au(f'{k}{i}.wav')}</td>" for k, _ in cols) + "</tr>")
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Voice conversion round 2</title><style>"
            "body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1700px;margin:auto;padding:16px;line-height:1.7}"
            "table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:13px}"
            "th{background:#f3f5f5}audio{width:100%}.ref{background:#eef6f6;border:1px solid #cde;padding:10px;margin:10px 0;border-radius:8px}"
            f".ref audio{{max-width:420px}}</style><h1>صوت {html.escape(label)} · مقارنة</h1>"
            f'<div class="ref"><b>صوت {html.escape(label)} (المرجع):</b><br>{au("ref.wav")}</div>'
            "<p>ركّز على: الحروف (أبشر، بالتحديد...)، نضافة الصوت، والشبه بصوت الشركة.</p>"
            "<table><tr><th>الكلام</th><th>الأصلي (الـ bot)</th>" + "".join(f"<th>{c}</th>" for _, c in cols) + "</tr>"
            + "".join(rows) + f"</table><p>الوقت (ثانية): {html.escape(json.dumps(timings, ensure_ascii=False))}</p></html>")
    open(os.path.join(d, f"{page_name}.html"), "w", encoding="utf-8").write(page)
    print(json.dumps(timings, ensure_ascii=False), "->", os.path.join(d, f"{page_name}.html"))


# ───────────── full conversion: every bot clip -> the target voice (the user's pick: F44d) ─────────────
BATCH_VC = r'''
import argparse, glob, json, os, sys, time
sys.argv = [sys.argv[0]] + sys.argv[1:]
import inference as I
ap = argparse.ArgumentParser()
ap.add_argument("--list"); ap.add_argument("--target"); ap.add_argument("--output")
ap.add_argument("--checkpoint"); ap.add_argument("--config")
ap.add_argument("--diffusion-steps", type=int); ap.add_argument("--inference-cfg-rate", type=float)
ap.add_argument("--auto-f0-adjust", type=lambda s: s == "True"); ap.add_argument("--semi-tone-shift", type=int)
a = ap.parse_args()
args = argparse.Namespace(source=None, target=a.target, output=a.output, diffusion_steps=a.diffusion_steps,
                          length_adjust=1.0, inference_cfg_rate=a.inference_cfg_rate, f0_condition=True,
                          auto_f0_adjust=a.auto_f0_adjust, semi_tone_shift=a.semi_tone_shift,
                          checkpoint=a.checkpoint, config=a.config, fp16=True)
models = I.load_models(args)                      # once, instead of once per clip
I.load_models = lambda _a: models
files = open(a.list).read().split()
t0 = time.time()
for n, f in enumerate(files, 1):
    args.source = f
    try:
        I.main(args)
    except Exception as e:                        # one bad clip must not stop the chunk
        print("FAILED", f, repr(e)[:200], flush=True)
    if n % 25 == 0:
        print(f"{n}/{len(files)} {time.time() - t0:.0f}s", flush=True)
'''


@app.function(image=image, gpu="A100-80GB", volumes={"/vol": vol}, timeout=6 * 3600, memory=32768)
def convert_chunk(ids: list, target: str = "company", preset: str = "F44d", out_dir: str = "company_raw"):
    import glob
    import os
    import subprocess
    import time

    import numpy as np
    import soundfile as sf

    os.chdir("/seed-vc")
    _prep(target, want_src=False)                 # same 25 s reference as the listening tests
    open("batch_vc.py", "w").write(BATCH_VC)
    os.makedirs("/tmp/vc_out", exist_ok=True)
    steps_d, cfg_r, adj, semi = F44_PRESETS[preset]
    mdir = f"/vol/vc_models/{target}_44k"
    ck, cf = sorted(glob.glob(f"{mdir}/*.pth"))[-1], glob.glob(f"{mdir}/*.yml")[0]
    dest = f"/vol/real/{out_dir}"
    os.makedirs(dest, exist_ok=True)
    todo = [i for i in ids if not os.path.exists(f"{dest}/{i}.wav")]
    open("/tmp/list.txt", "w").write("\n".join(f"/vol/real/bot_raw/{i}.wav" for i in todo))
    t0 = time.time()
    p = subprocess.run(["python", "batch_vc.py", "--list", "/tmp/list.txt", "--target", "/tmp/ref.wav", "--output", "/tmp/vc_out",
                        "--checkpoint", ck, "--config", cf, "--diffusion-steps", str(steps_d), "--inference-cfg-rate", str(cfg_r),
                        "--auto-f0-adjust", adj, "--semi-tone-shift", str(semi)], capture_output=True, text=True)
    print(p.stdout[-1500:], p.stderr[-1500:] if p.returncode else "", flush=True)
    done, failed, ratio = 0, [], []
    outs = glob.glob("/tmp/vc_out/*.wav")
    for i in todo:
        cand = [f for f in outs if f"vc_{i}_" in os.path.basename(f)]
        if not cand:
            failed.append(i)
            continue
        y, sr = sf.read(cand[0], dtype="float32")
        a, f = int(0.07 * sr), int(0.025 * sr)          # Seed-VC onset burst
        y[:a] = 0
        y[a:a + f] *= np.linspace(0, 1, f, dtype=np.float32)
        ratio.append(len(y) / sr / sf.info(f"/vol/real/bot_raw/{i}.wav").duration)
        sf.write(f"{dest}/{i}.wav", y, sr, subtype="PCM_16")
        done += 1
    vol.commit()
    took = time.time() - t0
    return {"done": done, "skipped_existing": len(ids) - len(todo), "failed": failed, "sec": round(took),
            "sec_per_clip": round(took / max(done, 1), 2), "len_ratio": [round(min(ratio), 3), round(max(ratio), 3)] if ratio else None}


@app.function(image=image, volumes={"/vol": vol}, timeout=600)
def list_bot():
    import glob
    import os
    return sorted(os.path.basename(p)[:-4] for p in glob.glob("/vol/real/bot_raw/*.wav") if "partial" not in p)


@app.local_entrypoint()
def convert_all(target: str = "company", preset: str = "F44d", workers: int = 10, limit: int = 0):
    import json
    import time

    ids = list_bot.remote()
    if limit:
        ids = ids[:limit]
    chunks = [ids[k::workers] for k in range(workers)]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    print(f"{len(ids)} clips -> {len(chunks)} GPUs", flush=True)
    total = {"done": 0, "failed": []}
    for r in convert_chunk.map(chunks, kwargs={"target": target, "preset": preset}, return_exceptions=True):
        if isinstance(r, Exception):
            print("CHUNK FAILED", repr(r)[:300], flush=True)
            continue
        print("chunk", json.dumps(r), flush=True)
        total["done"] += r["done"] + r["skipped_existing"]
        total["failed"] += r["failed"]
    print("CONVERT_DONE", json.dumps({"converted": total["done"], "failed": len(total["failed"]),
                                      "failed_ids": total["failed"][:30], "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


@app.function(image=image, timeout=600)
def peek(cmd: str):
    import subprocess
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd="/seed-vc").stdout[-12000:]


@app.local_entrypoint()
def show(cmd: str = "grep -n '^def \|^    def \|load_models\|global ' inference.py"):
    print(peek.remote(cmd))


# ───────────── room tone: the converted clips have dead-silent pauses (exact zeros); the bot data has ~-60 dB
# room tone. A TTL trained on dead silence makes the vocoder leave ticks in the pauses ("tak tak"). ─────────────
@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, memory=8192, cpu=4)
def room_tone_chunk(ids: list, src: str = "company_raw", dst: str = "company_raw_rt", db: float = -64.0):
    import os

    import numpy as np
    import soundfile as sf

    os.makedirs(f"/vol/real/{dst}", exist_ok=True)
    done = 0
    for i in ids:
        out = f"/vol/real/{dst}/{i}.wav"
        if os.path.exists(out):
            continue
        y, sr = sf.read(f"/vol/real/{src}/{i}.wav", dtype="float32")
        rng = np.random.default_rng(abs(hash(i)) % (2 ** 32))
        n = rng.standard_normal(len(y) + 64).astype(np.float32)
        n = np.convolve(n, np.ones(8, np.float32) / 8, "same")[: len(y)]          # soft, low-passed hiss
        n *= (10 ** (db / 20)) / (np.sqrt(np.mean(n ** 2)) + 1e-9)
        sf.write(out, np.clip(y + n, -1, 1), sr, subtype="PCM_16")
        done += 1
    vol.commit()
    return done


@app.local_entrypoint()
def room_tone(src: str = "company_raw", dst: str = "company_raw_rt", db: float = -64.0, workers: int = 16):
    ids = list_bot.remote()
    chunks = [ids[k::workers] for k in range(workers)]
    n = sum(room_tone_chunk.map(chunks, kwargs={"src": src, "dst": dst, "db": db}))
    print(f"ROOM_TONE_DONE {n} clips -> /vol/real/{dst}")


# ───────────── better: fill the dead-silent pauses with the ORIGINAL bot clip's own pauses (same timing:
# Seed-VC keeps length 0.995-1.0). Only where the converted clip is dead AND the bot is quiet (no speech). ─────────
@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, memory=8192, cpu=4)
def bot_pause_chunk(ids: list, src: str = "company_raw", dst: str = "company_raw_bp", dead_db: float = -60.0,
                    bot_quiet_db: float = -40.0):
    import os

    import librosa
    import numpy as np
    import soundfile as sf

    os.makedirs(f"/vol/real/{dst}", exist_ok=True)
    stats = {"done": 0, "filled_pct": []}
    for i in ids:
        out = f"/vol/real/{dst}/{i}.wav"
        if os.path.exists(out):
            continue
        y, sr = sf.read(f"/vol/real/{src}/{i}.wav", dtype="float32")
        b, sb = sf.read(f"/vol/real/bot_raw/{i}.wav", dtype="float32")
        b = b.mean(1) if b.ndim > 1 else b
        if sb != sr:
            b = librosa.resample(b, orig_sr=sb, target_sr=sr)
        b = np.pad(b, (0, max(0, len(y) - len(b))))[: len(y)]
        w = int(0.01 * sr)
        n = len(y) // w
        db = lambda x: 20 * np.log10(np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(1)) + 1e-9)  # noqa: E731
        fill = (db(y) < dead_db) & (db(b) < bot_quiet_db)
        m = np.repeat(fill.astype(np.float32), w)
        r = int(0.005 * sr)
        m = np.convolve(m, np.ones(r, np.float32) / r, "same")                    # 5 ms crossfades
        m = np.concatenate([m, np.zeros(len(y) - len(m), np.float32)])
        sf.write(out, np.clip(y * (1 - m) + b * m, -1, 1), sr, subtype="PCM_16")
        stats["done"] += 1
        stats["filled_pct"].append(float(fill.mean() * 100))
    vol.commit()
    return stats


@app.local_entrypoint()
def bot_pauses(src: str = "company_raw", dst: str = "company_raw_bp", workers: int = 16):
    import statistics
    ids = list_bot.remote()
    chunks = [ids[k::workers] for k in range(workers)]
    done, pct = 0, []
    for s in bot_pause_chunk.map(chunks, kwargs={"src": src, "dst": dst}):
        done += s["done"]
        pct += s["filled_pct"]
    print(f"BOT_PAUSES_DONE {done} clips -> /vol/real/{dst}; pause frames filled: median {statistics.median(pct):.1f}% "
          f"p90 {sorted(pct)[int(len(pct) * 0.9)]:.1f}%")
