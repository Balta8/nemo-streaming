"""Upload the results to Hugging Face as PRIVATE model repos (token from the Modal secret `huggingface-secret`).

  <user>/habibi-tts-arabic-bot      Habibi (F5-TTS) MSA fine-tuned on the bot voice, with tags
      model.safetensors (final, EMA weights only), model_<N>.safetensors (earlier checkpoints), vocab.txt, tags.json,
      eval/ (listening page + audio), README.md
  <user>/supertonic-arabic-sada     Supertonic 3 Arabic fine-tune: /best/2026-11-27 and /best/2026-11-28
      (ttl, voice_style, vocoder, encoder) + BEST.md

No training audio is uploaded.     Run:  modal run st_hf_upload.py --steps 4000,10000
"""
import modal

app = modal.App("hf-upload")
vol = modal.Volume.from_name("supertonic-ar")
out = modal.Volume.from_name("habibi-bot-ft")
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.25", "torch", "safetensors", "numpy")

HABIBI_README = """---
license: apache-2.0
language: [ar]
pipeline_tag: text-to-speech
tags: [f5-tts, habibi-tts, arabic, qatari, voice-cloning]
base_model: SWivid/Habibi-TTS
---
# Habibi-TTS · Arabic bot voice (private)

[Habibi-TTS](https://huggingface.co/SWivid/Habibi-TTS) **Specialized/MSA** (Apache 2.0, F5-TTS) fine-tuned on ~10 h of a
single Arabic customer-service voice (MSA, Qatari and mixed Arabic/English) with inline emotion and event tags.

## Files
- `model.safetensors` — final checkpoint (EMA weights), {final_step} updates
- `model_<N>.safetensors` — earlier checkpoints
- `vocab.txt` — the MSA vocab **plus 13 tag characters** (use it, not the stock vocab)
- `tags.json` — tag → character map used in training (Unicode private use, U+E000…)
- `eval/index.html` — listening page: before vs after vs Supertonic, tags, cloning

## Use (f5-tts)
```python
from f5_tts.api import F5TTS
tags = json.load(open("tags.json"))            # {"happy": "\\ue000", ...}
def enc(t):                                    # same text encoding as training
    t = re.sub(r"<\\s*([a-z -]+?)\\s*>", lambda m: tags.get(m[1].replace(" ", "-"), " "), t)
    return t.replace("،", ",").replace("؛", ",").replace("؟", "?")   # the vocab has no Arabic punctuation
m = F5TTS(model="F5TTS_v1_Base", ckpt_file="model.safetensors", vocab_file="vocab.txt")
wav, sr, _ = m.infer(ref_file="ref.wav", ref_text=enc(ref_text), gen_text=enc("<happy> أهلا <laugh> وسهلا"), speed=0.9, seed=0)
```
Tags: emotions `happy sad calm angry` (start of text); events `laugh sigh breath gasp crying cough whispering short-pause long-pause`.

## Training
lr 1e-5, 38,400 frames/batch, A100-80GB, 3,159 clips (9.97 h), 64 clips held out. Speed 0.9 at inference
(the base model speaks fast). License: base model Apache 2.0 (SWivid Specialized/MSA).
"""

SUPERTONIC_README = """---
license: openrail
language: [ar]
pipeline_tag: text-to-speech
tags: [supertonic, arabic, qatari]
---
# Supertonic 3 · Arabic fine-tune "Sada" (private)

Folders `2026-11-27/` (4.5 h of bot data) and `2026-11-28/` (10.4 h): `ttl.safetensors` (text encoder + vector estimator +
duration predictor), `voice_style.json` (learned bot voice), `vocoder.safetensors` (fine-tuned official vocoder),
`encoder.safetensors` (audio → latent encoder used to build training data). See `BEST.md`.
Base: Supertone Supertonic 3 (OpenRAIL; check its use restrictions before commercial deployment).
Known issue: preset voices (M1…F5) drift toward the bot voice on long text with these weights.
"""


@app.function(image=image, volumes={"/vol": vol, "/out": out}, secrets=[modal.Secret.from_name("huggingface-secret")],
              timeout=3 * 3600, memory=32768)
def upload(steps: list, eval_files: dict, best_md: str):
    import json
    import os
    import tempfile

    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_API_TOKEN")
    if not token:
        raise RuntimeError(f"no HF token in secret huggingface-secret (vars: {[k for k in os.environ if 'HF' in k or 'HUGG' in k]})")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    report = {}

    def ema_only(pt: str, dst: str) -> int:
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        sd = ck.get("ema_model_state_dict", ck)
        sd = {k: v.contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
        save_file(sd, dst)
        return ck.get("update", -1)

    # ── Habibi ──
    repo = f"{user}/habibi-tts-arabic-bot"
    api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
    with tempfile.TemporaryDirectory() as tmp:
        final = ema_only("/out/ckpts/bot/model_last.pt", f"{tmp}/model.safetensors")
        for s in steps:
            p = f"/out/ckpts/bot/model_{s}.pt"
            if os.path.exists(p) and str(s) != str(final):
                ema_only(p, f"{tmp}/model_{s}.safetensors")
        prep = json.load(open("/out/prep.json"))
        open(f"{tmp}/tags.json", "w", encoding="utf-8").write(json.dumps(prep["tags"], ensure_ascii=False, indent=1))
        open(f"{tmp}/vocab.txt", "w", encoding="utf-8").write(open("/out/data/bot_custom/vocab.txt", encoding="utf-8").read())
        open(f"{tmp}/README.md", "w", encoding="utf-8").write(HABIBI_README.replace("{final_step}", str(final)))
        os.makedirs(f"{tmp}/eval", exist_ok=True)
        for k, v in eval_files.items():
            open(f"{tmp}/eval/{k}", "wb").write(v)
        api.upload_folder(folder_path=tmp, repo_id=repo, commit_message=f"Habibi bot fine-tune, {final} updates")
        report["habibi"] = {"repo": repo, "final_update": final, "files": sorted(os.listdir(tmp))}

    # ── Supertonic ──
    repo2 = f"{user}/supertonic-arabic-sada"
    api.create_repo(repo2, private=True, exist_ok=True, repo_type="model")
    with tempfile.TemporaryDirectory() as tmp:
        open(f"{tmp}/README.md", "w", encoding="utf-8").write(SUPERTONIC_README)
        open(f"{tmp}/BEST.md", "w", encoding="utf-8").write(best_md)
        api.upload_file(path_or_fileobj=f"{tmp}/README.md", path_in_repo="README.md", repo_id=repo2)
        api.upload_file(path_or_fileobj=f"{tmp}/BEST.md", path_in_repo="BEST.md", repo_id=repo2)
    for day in ("2026-11-27", "2026-11-28"):
        api.upload_folder(folder_path=f"/vol/best/{day}", path_in_repo=day, repo_id=repo2, commit_message=f"Supertonic Sada {day}")
    report["supertonic"] = {"repo": repo2, "folders": ["2026-11-27", "2026-11-28"]}
    for r in (repo, repo2):
        info = api.model_info(r, files_metadata=True)
        report[r] = {"private": info.private, "files": len(info.siblings),
                     "size_gb": round(sum((s.size or 0) for s in info.siblings) / 1e9, 2)}
    print(json.dumps(report, indent=1), flush=True)
    return report


@app.function(image=image, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=300)
def check():
    import os
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_API_TOKEN")
    names = [k for k in os.environ if "HF" in k or "HUGG" in k]
    if not token:
        print("CHECK", {"ok": False, "vars": names})
        return
    api = HfApi(token=token)
    who = api.whoami()
    role = (who.get("auth", {}).get("accessToken", {}) or {}).get("role")
    made = {}
    for name in ("habibi-tts-arabic-bot", "supertonic-arabic-sada"):          # empty private repos: proves write access
        try:
            url = api.create_repo(f"{who['name']}/{name}", private=True, exist_ok=True, repo_type="model")
            made[name] = {"ok": True, "private": api.model_info(f"{who['name']}/{name}").private, "url": str(url)}
        except Exception as e:
            made[name] = {"ok": False, "error": str(e)[:200]}
    print("CHECK", {"ok": True, "user": who["name"], "token_role": role, "repos": made})


@app.local_entrypoint()
def main(steps: str = "4000,10000"):
    import json
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    ev = os.path.join(here, "habibi_eval")
    eval_files = {f: open(os.path.join(ev, f), "rb").read() for f in os.listdir(ev)} if os.path.isdir(ev) else {}
    best_md = open(os.path.join(here, "BEST.md"), encoding="utf-8").read()
    report = upload.remote(steps.split(","), eval_files, best_md)
    json.dump(report, open(os.path.join(here, "hf_upload_report.json"), "w"), indent=1)
    print("uploaded:", json.dumps(report))


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def upload_best(day: str, best_md: str):
    import os
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_API_TOKEN")
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/supertonic-arabic-sada"
    api.upload_folder(folder_path=f"/vol/best/{day}", path_in_repo=day, repo_id=repo, commit_message=f"Supertonic {day}")
    api.upload_file(path_or_fileobj=best_md.encode("utf-8"), path_in_repo="BEST.md", repo_id=repo)
    info = api.model_info(repo, files_metadata=True)
    return {"repo": repo, "private": info.private, "files": sorted(s.rfilename for s in info.siblings if s.rfilename.startswith(day))}


@app.local_entrypoint()
def best(day: str = "2026-11-29-company"):
    import os
    md = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "BEST.md"), encoding="utf-8").read()
    print("UPLOADED", upload_best.remote(day, md))
