"""Put the Habibi (F5-TTS) bot fine-tune where Speech Studio can read it: volume supertonic-ar at /habibi/.

  /habibi/model.safetensors   final EMA weights (from habibi-bot-ft /ckpts/bot/model_last.pt)
  /habibi/vocab.txt           MSA vocab + 13 tag characters
  /habibi/tags.json           tag -> private-use character
  /habibi/ref.wav, ref.txt    the bot reference clip the eval used (voice prompt for F5)

Run:  modal run st_habibi_export.py
"""
import modal

app = modal.App("habibi-export")
vol = modal.Volume.from_name("supertonic-ar")
out = modal.Volume.from_name("habibi-bot-ft")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "safetensors", "numpy", "soundfile")


@app.function(image=image, volumes={"/vol": vol, "/out": out}, timeout=1800, memory=32768)
def export():
    import json
    import os

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import save_file

    os.makedirs("/vol/habibi", exist_ok=True)
    ck = torch.load("/out/ckpts/bot/model_last.pt", map_location="cpu", weights_only=False)
    sd = ck.get("ema_model_state_dict", ck)
    save_file({k: v.contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}, "/vol/habibi/model.safetensors")
    open("/vol/habibi/vocab.txt", "w", encoding="utf-8").write(open("/out/data/bot_custom/vocab.txt", encoding="utf-8").read())
    prep = json.load(open("/out/prep.json"))
    json.dump(prep["tags"], open("/vol/habibi/tags.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    r = next(r for r in recs[-64:] + recs if r.get("emotion") is None and not r.get("events") and 4.5 <= r["sec"] <= 10)
    sf.write("/vol/habibi/ref.wav", r["wav"].astype(np.float32) / 32767, 44100)
    open("/vol/habibi/ref.txt", "w", encoding="utf-8").write(r["text"])
    vol.commit()
    return {"update": ck.get("update"), "ref_text": r["text"], "ref_sec": r["sec"], "files": sorted(os.listdir("/vol/habibi"))}


@app.local_entrypoint()
def main():
    print("EXPORTED", export.remote())
