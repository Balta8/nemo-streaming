"""Upload the bot-voice TTS dataset (10 h + focus hour) to a PRIVATE Hugging Face dataset repo, from the Modal volume.

Source: /vol/real/bot_raw/<id>.wav (48 kHz mono) + /vol/real/batch-10h.jsonl + /vol/real/focus-1h.jsonl.
Layout (HF "audiofolder", loads with datasets.load_dataset):
  data/<id>.wav
  metadata.csv   file_name, text (training text with tags), teacher_text (what the bot was sent, with hints),
                 text_display (numbers as digits), emotion, events, arabic_variety, focus, source, seconds
  README.md
Token: Modal secret huggingface-secret.     Run:  modal run st_hf_dataset.py [--repo bot-voice-arabic-tts]
"""
import modal

app = modal.App("hf-dataset")
vol = modal.Volume.from_name("supertonic-ar")
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.30", "hf_xet", "soundfile", "numpy")

README = """---
license: other
language: [ar]
task_categories: [text-to-speech]
tags: [arabic, qatari, tts, emotion-tags]
pretty_name: Bot voice Arabic TTS
---
# Bot voice · Arabic TTS dataset (private)

One synthetic customer-service voice, MSA / Qatari / mixed Arabic with English inserts, with inline emotion and
event tags. {n} clips, {hours:.2f} h, 48 kHz mono WAV.

- `batch-10h` — the general set (booking, delivery, real estate, app support, visits, directions)
- `focus-1h` — extra coverage of numbers / dates / money (spoken as words, same verbalizer as the Speech Studio),
  the company name EBLA in technical sentences, ownership and real-estate terms (التملك ...), and Qatar places

Columns: `text` is the training text (emotion tag first, e.g. `<sad> ... <breath> ...`, undiacritized);
`teacher_text` is what the voice was generated from (pronunciation hints, its own tag spelling).
Emotions: happy sad calm angry. Events: laugh sigh breath gasp crying cough whispering short-pause long-pause.
"""


COMPANY_README = """---
license: other
language: [ar]
task_categories: [text-to-speech]
tags: [arabic, qatari, tts, emotion-tags, voice-conversion]
pretty_name: Company voice Arabic TTS (converted)
---
# Company voice · Arabic TTS dataset (private)

The bot-voice dataset (`bot-voice-arabic-tts`) converted to the company's own voice with Seed-VC
(44 kHz f0 model fine-tuned on 4.66 min of the company recordings; auto-f0 off, +3 semitones, 50 steps, cfg 0.7).
Words, timing, emotions and events are the bot's; the timbre is the company voice. {n} clips, {hours:.2f} h, 44.1 kHz.
The dead-silent pauses Seed-VC leaves were filled with the original bot clip's own pauses (same timing).
Columns are the same as the bot dataset (`text` = training text with tags).
"""


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("huggingface-secret")],
              timeout=4 * 3600, memory=16384)
def upload(repo_name: str, raw: str = "bot_raw", readme: str = ""):
    import csv
    import glob
    import json
    import os
    import shutil

    import soundfile as sf
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_API_TOKEN")
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/{repo_name}"
    rows = {}
    for name, source in (("batch-10h.jsonl", "batch-10h"), ("focus-1h.jsonl", "focus-1h")):
        p = f"/vol/real/{name}"
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    r["_source"] = source
                    rows[r["id"]] = r
    out = "/tmp/ds"
    os.makedirs(f"{out}/data", exist_ok=True)
    meta, total, missing = [], 0.0, 0
    for p in sorted(glob.glob(f"/vol/real/{raw}/*.wav")):
        cid = os.path.basename(p)[:-4]
        r = rows.get(cid)
        if r is None or "partial" in cid:
            missing += 1
            continue
        sec = sf.info(p).duration
        total += sec
        shutil.copy(p, f"{out}/data/{cid}.wav")
        meta.append({"file_name": f"data/{cid}.wav", "text": r["train_text"], "teacher_text": r["teacher_text"],
                     "text_display": r.get("text_display", ""), "emotion": r.get("emotion") or "",
                     "events": " ".join(r.get("events") or []), "arabic_variety": r.get("arabic_variety", ""),
                     "focus": r.get("focus", ""), "source": r["_source"], "seconds": round(sec, 2)})
    with open(f"{out}/metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    open(f"{out}/README.md", "w", encoding="utf-8").write((readme or README).format(n=len(meta), hours=total / 3600))
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    # upload_large_folder is not in every huggingface_hub version: plain upload_folder, 500 clips per commit
    names = sorted(os.listdir(f"{out}/data"))
    for k in range(0, len(names), 500):
        part = f"/tmp/part{k}"
        os.makedirs(part, exist_ok=True)
        for n in names[k:k + 500]:
            os.link(f"{out}/data/{n}", f"{part}/{n}")
        api.upload_folder(folder_path=part, path_in_repo="data", repo_id=repo, repo_type="dataset",
                          commit_message=f"audio {k + 1}-{min(k + 500, len(names))}")
        shutil.rmtree(part)
        print(f"uploaded {min(k + 500, len(names))}/{len(names)}", flush=True)
    for f in ("metadata.csv", "README.md"):
        api.upload_file(path_or_fileobj=f"{out}/{f}", path_in_repo=f, repo_id=repo, repo_type="dataset")
    info = api.dataset_info(repo)
    report = {"repo": repo, "private": info.private, "clips": len(meta), "hours": round(total / 3600, 2),
              "focus_clips": sum(m["source"] == "focus-1h" for m in meta), "wav_without_text": missing}
    print("HF_DATASET", json.dumps(report), flush=True)
    return report


@app.local_entrypoint()
def main(repo: str = "bot-voice-arabic-tts", raw: str = "bot_raw", company: bool = False):
    print("uploaded:", upload.remote(repo, raw, COMPANY_README if company else ""))
