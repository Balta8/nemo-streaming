"""Step 7: pilot Arabic fine-tune of Supertonic 3's text-to-latent (TTL) model on real speech.

prep  : encode ClArTTS (/vol/real/clartts.pt) with encoder v2 -> x144 latents + undiacritized text
        -> /vol/ft/clartts_v2.pt  (the last 100 clips are held out for eval)
train : fine-tune text encoder + vector estimator + duration predictor with
          - flow-matching loss on the encoder-v2 latents (same parameterisation as the pretrained model)
          - 10% unconditional batches (Supertonic's CFG special tokens) so CFG keeps working
          - duration loss (log-L1 on the utterance length)
        and a NEW learnable speaker style (style_ttl [1,50,256], style_dp [1,8,16]) initialised from M1,
        because there is no style encoder. The style keys (k_context) stay frozen.
        Eval: FM loss + duration error on held-out clips, and synthesized samples (held-out ClArTTS texts +
        modern MSA sentences) decoded with the OFFICIAL vocoder. Step 0 = stock model with the M1 voice.

Run:  modal run st_ft.py::prep
      modal run st_ft.py::train --steps 200 --eval-every 100 --run ft_smoke
      modal run --detach st_ft.py::train

Bot data (night run, see CLAUDE.md runbook):
      powershell -ExecutionPolicy Bypass -File upload_bot.ps1
      modal run st_ft.py::prep_bot          # prints suggested --init-voice and --n-val
      modal run --detach st_ft.py::train --data bot_v2 --run ft_bot_v1 --init-voice <F1|M1> --n-val <N> \
          --steps 8000 --eval-every 1000
"""
import modal

app = modal.App("supertonic-ar-ft")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)
HOPC = 512 * 6
HARAKAT = "ًٌٍَُِّْٰٕٓٔـ"
MODERN = [
    "أعلنت وزارة الصحة عن إطلاق حملة توعية جديدة للحد من انتشار الأمراض المزمنة.",
    "هل يمكنك أن تخبرني عن موعد انطلاق الرحلة القادمة إلى الدوحة؟",
    "نرحب بكم في خدمة العملاء، ويسعدنا أن نساعدكم في أي استفسار.",
    "تشهد المنطقة تطورا ملحوظا في مجال الذكاء الاصطناعي والخدمات الرقمية.",
]
# expression-tag checks (bot data only); tag names match train_text in batch-10h.jsonl
TAGGED = [
    "<happy> أهلا وسهلا! <laugh> يسعدني أخدمك اليوم، وش تحتاج؟",
    "<sad> <sigh> للأسف الطلب تأخر شوي، بس إن شاء الله يوصلك قريب.",
    "<calm> خذ وقتك، <short-pause> وأنا موجود إذا احتجت أي شيء.",
    "<angry> لو سمحت، لازم نلتزم بالموعد المحدد، <breath> ما نقدر نأجله مرة ثانية.",
    "تم تأكيد الحجز في لوسيل. <whispering> وبيني وبينك، العرض هذا ما يتكرر.",
    "<happy> <gasp> مبروك! طلبك وصل قبل الموعد. <long-pause> تحتاج شي ثاني؟",
]
EVAL_BOT = ("00001", "00005", "00009", "00011")


def clean_text(t):
    import re
    import unicodedata
    t = unicodedata.normalize("NFC", t)
    t = "".join(c for c in t if c not in HARAKAT)
    return re.sub(r"\s+", " ", t).strip()


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3600, memory=32768)
def prep(enc_run: str = "enc_distill_v2", ckpt: str = "encoder_step30000"):
    import os

    import numpy as np
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, _paths

    _paths()
    from bluecodec import BlueCodec

    torch.set_grad_enabled(False)
    st = ST3("cuda")
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device="cuda")
    melx = codec.mel_transform.to("cuda")
    enc = codec.encoder.eval()
    enc.load_state_dict(load_file(f"{V}/runs/{enc_run}/{ckpt}.safetensors"))
    recs = torch.load(f"{V}/real/clartts.pt", weights_only=False)
    out, bad = [], 0
    for i, r in enumerate(recs):
        text = clean_text(r["text"])
        if not text or not st.text_ok(text, "ar"):
            bad += 1
            continue
        w = r["wav"].astype(np.float32) / 32767
        w = w[: len(w) // HOPC * HOPC]
        wt = torch.from_numpy(w).cuda()[None]
        x1 = st.to_x144(enc(melx(wt))[..., : wt.shape[-1] // 512])[0]
        out.append(dict(x1=x1.half().cpu(), text=text, sec=len(w) / 44100, wav=r["wav"][: len(w)]))
        if i % 1000 == 0:
            print(f"{i}/{len(recs)} encoded, {bad} rejected texts; e.g. {text[:60]}", flush=True)
    os.makedirs(f"{V}/ft", exist_ok=True)
    torch.save(out, f"{V}/ft/clartts_v2.pt")
    vol.commit()
    print(f"saved {len(out)} clips ({sum(r['sec'] for r in out) / 3600:.2f} h), rejected {bad}")


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3 * 3600, memory=32768)
def prep_bot(enc_run: str = "enc_distill_v2", ckpt: str = "encoder_step30000", max_sec: float = 40.0, raw: str = "bot_raw", out: str = "bot_v2",
             n_val: int = 60):
    """Bot clips (/vol/real/bot_raw/<id>.wav, 48 kHz) + train_text from /vol/real/batch-10h.jsonl
    -> /vol/ft/bot_v2.pt. Tags (emotion + events) stay in the text. Val = the 4 listening-test clips
    + the last n_val ids; stored LAST so train() takes them as the held-out tail."""
    import glob
    import json
    import os

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, _paths

    _paths()
    from bluecodec import BlueCodec

    torch.set_grad_enabled(False)
    rows = {}
    # batch-10h = the original 10 h; focus-1h = the 2026-11-29 hour on numbers / EBLA / real estate (ids 90001+)
    for name in ("batch-10h.jsonl", "focus-1h.jsonl"):
        if not os.path.exists(f"{V}/real/{name}"):
            continue
        for line in open(f"{V}/real/{name}", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    st = ST3("cuda")
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device="cuda")
    melx = codec.mel_transform.to("cuda")
    enc = codec.encoder.eval()
    enc.load_state_dict(load_file(f"{V}/runs/{enc_run}/{ckpt}.safetensors"))
    paths = sorted(p for p in glob.glob(f"{V}/real/{raw}/*.wav") if "partial" not in p)   # raw=company_raw: VC copy
    recs, skipped, f0s = [], {"no_row": 0, "bad_text": 0, "too_long": 0}, []
    for p in paths:
        cid = os.path.basename(p)[:-4]
        r = rows.get(cid)
        if r is None:
            skipped["no_row"] += 1
            continue
        text = clean_text(r["train_text"])
        if not st.text_ok(text, "ar"):
            skipped["bad_text"] += 1
            if skipped["bad_text"] <= 3:
                print("rejected text:", text[:80], flush=True)
            continue
        y, sr0 = sf.read(p, dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        if sr0 != 44100:
            y = librosa.resample(y, orig_sr=sr0, target_sr=44100)
        if len(y) / 44100 > max_sec:
            skipped["too_long"] += 1
            continue
        if len(f0s) < 40:
            f0, _, _ = librosa.pyin(y[: 44100 * 4], fmin=60, fmax=400, sr=44100)
            if np.isfinite(f0).any():
                f0s.append(float(np.nanmedian(f0)))
        y = y[: len(y) // HOPC * HOPC]
        wt = torch.from_numpy(y).cuda()[None]
        x1 = st.to_x144(enc(melx(wt))[..., : wt.shape[-1] // 512])[0]
        recs.append(dict(x1=x1.half().cpu(), text=text, sec=len(y) / 44100, id=cid,
                         wav=(np.clip(y, -1, 1) * 32767).astype(np.int16),
                         emotion=r.get("emotion"), events=r.get("events") or [], variety=r.get("arabic_variety")))
    held = [r for r in recs if r["id"] in EVAL_BOT]
    rest = [r for r in recs if r["id"] not in EVAL_BOT]
    focus = [r for r in rest if r["id"] >= "90001"]          # the focus hour always trains (it sorts last otherwise)
    rest = [r for r in rest if r["id"] < "90001"]
    val = held + rest[-n_val:]
    train = rest[:-n_val] + focus
    os.makedirs(f"{V}/ft", exist_ok=True)
    torch.save(train + val, f"{V}/ft/{out}.pt")
    vol.commit()
    med_f0 = float(np.median(f0s)) if f0s else 0.0
    ev = {}
    for r in train:
        for e in r["events"]:
            ev[e] = ev.get(e, 0) + 1
    print(f"saved {len(train)} train + {len(val)} val clips ({sum(r['sec'] for r in train + val) / 3600:.2f} h) "
          f"-> /vol/ft/{out}.pt; skipped {skipped}")
    print(f"train events: {ev}")
    print(f"median f0 {med_f0:.0f} Hz -> suggested --init-voice {'F1' if med_f0 > 165 else 'M1'}; "
          f"use --n-val {len(val)} in train()")


@app.function(image=image, volumes={V: vol}, gpu="A100", timeout=1800, memory=32768)
def profile(data: str = "bot_v2", bs: int = 8):
    """Time each part of one training step on short-text vs long-text batches."""
    B = bs
    import time

    import numpy as np
    import torch

    from st_common import ST3

    dev = "cuda"
    st = ST3(dev)
    import models_base as mb
    att = next(m for m in st.te.modules() if isinstance(m, mb.RelPosAttention))
    for L in (1, 5, 9, 37):
        a = mb._orig_relpos(att, att.emb_rel_k, L)
        b = att._get_relative_embeddings(att.emb_rel_k, L)
        c = mb._orig_dp_rel(st.dp, st.dp.attn_emb_rel_k[0], L)
        d = st.dp._get_relative_embeddings(st.dp.attn_emb_rel_k[0], L)
        print(f"parity L={L}: te max|diff| {float((a - b).abs().max()):.2e} shape {tuple(a.shape)}=={tuple(b.shape)} | "
              f"dp max|diff| {float((c - d).abs().max()):.2e} shape {tuple(c.shape)}=={tuple(d.shape)}", flush=True)
    for m in (st.te, st.ve, st.dp):
        for p in m.parameters():
            p.requires_grad_(True)
    recs = torch.load(f"{V}/ft/{data}.pt", weights_only=False)
    recs.sort(key=lambda r: len(r["text"]))
    sttl, sdp = st.styles["M1"]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    for name, rs in (("short text", recs[len(recs) // 4: len(recs) // 4 + B]), ("long text", recs[-B:])):
        tids, tm = st.proc([r["text"] for r in rs], ["ar"] * B)
        tids, tm = T(tids), T(tm)
        L = max(r["x1"].shape[-1] for r in rs)
        x1 = torch.zeros(B, 144, L, device=dev)
        lm = torch.ones(B, 1, L, device=dev)
        for rep in range(3):
            t = [sync()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = st.te(tids, sttl.expand(B, -1, -1), tm); t.append(sync())
                tt = torch.rand(B, device=dev)
                v = st.ve(x1, emb, sttl.expand(B, -1, -1), lm, tm, tt * 1000, torch.full((B,), 1000.0, device=dev)); t.append(sync())
                d = st.dp(tids, sdp.expand(B, -1, -1), tm); t.append(sync())
            (v.float().pow(2).mean() + d.float().mean()).backward(); t.append(sync())
            if rep == 2:
                print(f"{name}: text tokens {tids.shape[-1]}, latent frames {L} | te {t[1]-t[0]:.3f}s ve {t[2]-t[1]:.3f}s "
                      f"dp {t[3]-t[2]:.3f}s backward {t[4]-t[3]:.3f}s", flush=True)
    import torch.profiler as tp
    rs = recs[-B:]
    tids, tm = st.proc([r["text"] for r in rs], ["ar"] * B)
    tids, tm = T(tids), T(tm)
    with tp.profile(activities=[tp.ProfilerActivity.CPU, tp.ProfilerActivity.CUDA]) as prof:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = st.te(tids, sttl.expand(B, -1, -1), tm)
            st.dp(tids, sdp.expand(B, -1, -1), tm).float().mean().backward()
        emb.float().mean().backward()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=900)
def padcheck(run: str = "ft_bot_v1", data: str = "bot_v2", n: int = 25):
    """Batched (plain / with text_lengths) vs one-by-one text encoder + duration outputs."""
    import json

    import numpy as np
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, text_lengths

    torch.set_grad_enabled(False)
    dev = "cuda"
    st = ST3(dev)
    recs = torch.load(f"{V}/ft/{data}.pt", weights_only=False)[-n:]
    texts = [r["text"] for r in recs]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731
    for label in ("stock", run):
        if label != "stock":
            sd = load_file(f"{V}/runs/{run}/ttl.safetensors")
            for name, m in (("te", st.te), ("dp", st.dp)):
                m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
            vs = json.load(open(f"{V}/runs/{run}/voice_style.json"))
            sttl = torch.tensor(vs["style_ttl"]["data"]).reshape(vs["style_ttl"]["dims"]).to(dev)
            sdp = torch.tensor(vs["style_dp"]["data"]).reshape(vs["style_dp"]["dims"]).to(dev)
        else:
            sttl, sdp = st.styles["M1"]
        single_e, single_d = [], []
        for t in texts:
            ti, mi = st.proc([t], ["ar"])
            single_e.append(st.te(T(ti), sttl, T(mi))[0])
            single_d.append(float(st.dp(T(ti), sdp, T(mi)).reshape(-1)[0]))
        tids, tm = st.proc(texts, ["ar"] * len(texts))
        tids, tm = T(tids), T(tm)
        lens = tm.sum(-1).reshape(-1).long()
        B = len(texts)
        for mode in ("plain batch", "batch + text_lengths"):
            if mode == "plain batch":
                e = st.te(tids, sttl.expand(B, -1, -1), tm)
                d = st.dp(tids, sdp.expand(B, -1, -1), tm).reshape(-1)
            else:
                with text_lengths(lens, tids.shape[-1]):
                    e = st.te(tids, sttl.expand(B, -1, -1), tm)
                    d = st.dp(tids, sdp.expand(B, -1, -1), tm).reshape(-1)
            de = max(float((e[i, :, : int(lens[i])] - single_e[i]).abs().max() / single_e[i].abs().max())
                     for i in range(B))
            dd = max(abs(float(d[i]) - single_d[i]) / single_d[i] for i in range(B))
            print(f"{label:12s} {mode:22s} max rel diff: emb {de:.2e} | duration {dd:.2e}", flush=True)


@app.function(image=image, volumes={V: vol}, gpu="A100", timeout=6 * 3600, memory=32768)
def train(steps: int = 8000, batch: int = 32, lr: float = 5e-5, style_lr: float = 5e-3, uncond_p: float = 0.1,
          eval_every: int = 2000, run: str = "ft_pilot_clartts", init_voice: str = "M1", data: str = "clartts_v2",
          n_val: int = 100, frame_budget: int = 0, skip_eval0: bool = False):
    """frame_budget > 0: length-bucketed batches (neighbours in duration order) whose size is capped so
    batch_size * longest_latent <= frame_budget (latent frames at 14.4/s); batch is then the max size."""
    import json
    import math
    import os
    import random
    import time

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import save_file

    from st_common import ST3, _paths, text_lengths

    _paths()
    from helper import get_latent_mask

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = f"{V}/runs/{run}"
    os.makedirs(f"{out}/samples", exist_ok=True)
    log = open(f"{out}/log.txt", "a")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    recs = torch.load(f"{V}/ft/{data}.pt", weights_only=False)
    val, tr = recs[-n_val:], recs[:-n_val]
    eval_texts = [r["text"] for r in val[:4]] + MODERN + (TAGGED if data.startswith(("bot", "company")) else [])
    P(f"train {len(tr)} clips ({sum(r['sec'] for r in tr) / 3600:.2f} h), val {len(val)}")
    P("args:", json.dumps(dict(steps=steps, batch=batch, lr=lr, style_lr=style_lr, uncond_p=uncond_p, init_voice=init_voice)))

    st = ST3(dev)
    te, ve, dp = st.te, st.ve, st.dp
    kctx = [ve.main_blocks[gi * 7 + 5].k_context for gi in range(4)]
    model_params = []
    for m in (te, ve, dp):
        for n, p in m.named_parameters():
            p.requires_grad_("k_context" not in n)
            if p.requires_grad:
                model_params.append(p)
    sttl0, sdp0 = st.styles[init_voice]
    sttl = torch.nn.Parameter(sttl0.clone())
    sdp = torch.nn.Parameter(sdp0.clone())
    opt = torch.optim.AdamW([dict(params=model_params, lr=lr, weight_decay=0.01),
                             dict(params=[sttl, sdp], lr=style_lr, weight_decay=0.0)], betas=(0.9, 0.98))
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    sig = 1e-8
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731

    def make_batch(rs):
        tids, tm = st.proc([r["text"] for r in rs], ["ar"] * len(rs))
        tids, tm = T(tids), T(tm)
        L = max(r["x1"].shape[-1] for r in rs)
        x1 = torch.zeros(len(rs), 144, L, device=dev)
        lm = torch.zeros(len(rs), 1, L, device=dev)
        for i, r in enumerate(rs):
            n = r["x1"].shape[-1]
            x1[i, :, :n] = r["x1"].to(dev).float()
            lm[i, :, :n] = 1
        sec = torch.tensor([r["sec"] for r in rs], device=dev)
        return tids, tm, x1, lm, sec

    def text_side(texts, s_ttl, s_dp):
        """Text encoder + duration predictor ONE SENTENCE AT A TIME (as at inference), then pad the outputs.
        Batched padding changes their replicate-padded convs at the sentence end; the fine-tuned model learned
        to rely on it and spoke ~14% fast when run alone (ft_bot_v1)."""
        # batched, but with st_common.text_lengths so padding behaves like a lone sentence (see padcheck)
        B = len(texts)
        tids, tm = st.proc(texts, ["ar"] * B)
        tids, tm = T(tids), T(tm)
        lens = tm.sum(-1).reshape(-1).long()
        with text_lengths(lens, tids.shape[-1]):
            emb = te(tids, s_ttl.expand(B, -1, -1), tm)
            d = dp(tids, s_dp.expand(B, -1, -1), tm).reshape(-1)
        return emb, tm, d

    def vfield(xt, emb, s_ttl, lm, tm, t, uncond):
        B = xt.shape[0]
        cs, ts = t * 1000.0, torch.full((B,), 1000.0, device=dev)
        if not uncond:
            return ve(xt, emb, s_ttl.expand(B, -1, -1), lm, tm, cs, ts)
        saved = [k.data.clone() for k in kctx]
        for k in kctx:
            k.data = st.skey_sp.clone()
        try:
            return ve(xt, st.txt_sp.expand(B, 256, emb.shape[-1]).contiguous(), st.sval_sp.expand(B, -1, -1),
                      lm, tm, cs, ts)
        finally:
            for k, s in zip(kctx, saved):
                k.data = s

    @torch.no_grad()
    def synth(text, s_ttl, s_dp, seed=0, nsteps=8, cfg=3.0, speed=1.0):
        tids, tm = st.proc([text], ["ar"])
        tids, tm = T(tids), T(tm)
        dur = (dp(tids, s_dp, tm).reshape(-1) / speed).float().cpu().numpy()
        emb = te(tids, s_ttl, tm)
        lm = T(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF))
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, lm.shape[-1], device=dev, generator=g) * lm
        for s in range(nsteps):
            t = torch.full((1,), s / nsteps, device=dev)
            vc = vfield(x, emb, s_ttl, lm, tm, t, False)
            vu = vfield(x, emb, s_ttl, lm, tm, t, True)
            x = (x + (vc + cfg * (vc - vu)) / nsteps) * lm
        x = x[..., : int(lm.sum())]
        return st.voc(x).reshape(-1).float().cpu().numpy()

    def save_weights(tag):  # tag "" -> ttl.safetensors / voice_style.json; "_step1000" -> per-eval copies
        sd = {}
        for name, m in (("te", te), ("ve", ve), ("dp", dp)):
            sd.update({f"{name}.{k}": v.detach().float().cpu().contiguous() for k, v in m.state_dict().items()})
        save_file(sd, f"{out}/ttl{tag}.safetensors")
        json.dump(dict(style_ttl=dict(dims=list(sttl.shape), data=sttl.detach().cpu().flatten().tolist()),
                       style_dp=dict(dims=list(sdp.shape), data=sdp.detach().cpu().flatten().tolist())),
                  open(f"{out}/voice_style{tag}.json", "w"))

    @torch.no_grad()
    def evaluate(step):
        for m in (te, ve, dp):
            m.eval()
        g = torch.Generator(device=dev).manual_seed(0)
        fms, derr, dratio = [], [], []
        for i in range(0, len(val), 25):
            _, _, x1, lm, sec = make_batch(val[i:i + 25])
            emb, tm, d = text_side([r["text"] for r in val[i:i + 25]], sttl, sdp)
            for t0 in (0.1, 0.3, 0.5, 0.7, 0.9):
                t = torch.full((len(sec),), t0, device=dev)
                x0 = torch.randn(x1.shape, device=dev, generator=g)
                xt = ((1 - (1 - sig) * t[:, None, None]) * x0 + t[:, None, None] * x1) * lm
                u = (x1 - (1 - sig) * x0) * lm
                v = vfield(xt, emb, sttl, lm, tm, t, False)
                fms.append(float(((v - u) ** 2 * lm).sum() / (lm.sum() * 144)))
            derr += ((d - sec).abs() / sec).tolist()
            dratio += (d / sec).tolist()
        res = dict(step=step, val_fm=float(np.mean(fms)), dur_err=float(np.mean(derr)),
                   dur_ratio=float(np.mean(dratio)))
        P("EVAL", json.dumps(res))
        for k, text in enumerate(eval_texts):
            wav = synth(text, sttl, sdp, seed=k)
            sf.write(f"{out}/samples/step{step}_s{k}.wav", wav, 44100)
        if step == 0:
            for k, r in enumerate(val[:4]):
                sf.write(f"{out}/samples/ref_s{k}.wav", r["wav"].astype(np.float32) / 32767, 44100)
            json.dump(eval_texts, open(f"{out}/samples/texts.json", "w", encoding="utf-8"), ensure_ascii=False)
        vol.commit()
        for m in (te, ve, dp):
            m.train()
        return res

    if not skip_eval0:
        evaluate(0)
    rng = random.Random(0)
    by_len = sorted(tr, key=lambda r: r["x1"].shape[-1])

    def sample_batch():
        if frame_budget <= 0:
            return [tr[rng.randrange(len(tr))] for _ in range(batch)]
        i = rng.randrange(len(by_len))
        L = by_len[i]["x1"].shape[-1]
        n = max(2, min(batch, frame_budget // max(L, 1)))
        lo = max(0, min(i - n + 1, len(by_len) - n))
        return by_len[lo:lo + n]   # the n clips just shorter than (or equal to) clip i

    t0 = time.time()
    for step in range(1, steps + 1):
        rs = sample_batch()
        _, _, x1, lm, sec = make_batch(rs)
        uncond = rng.random() < uncond_p
        B = len(rs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, tm, d = text_side([r["text"] for r in rs], sttl, sdp)
            d = d.float()
            t = torch.rand(B, device=dev)
            x0 = torch.randn_like(x1)
            xt = ((1 - (1 - sig) * t[:, None, None]) * x0 + t[:, None, None] * x1) * lm
            u = (x1 - (1 - sig) * x0) * lm
            v = vfield(xt, emb, sttl, lm, tm, t, uncond).float()
        lfm = ((v - u) ** 2 * lm).sum() / (lm.sum() * 144)
        ldur = (torch.log(d.clamp(min=0.05)) - torch.log(sec)).abs().mean()
        loss = lfm + ldur
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model_params + [sttl, sdp], 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or (step <= 50 and step % 10 == 0):
            P(f"step {step} fm={lfm.item():.4f} dur={ldur.item():.3f} uncond={int(uncond)} B={B} L={x1.shape[-1]} gn={float(gn):.2f} "
              f"lr={sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.3f}s/it")
        if step % eval_every == 0 or step == steps:
            save_weights(f"_step{step}")
            evaluate(step)
    save_weights("")
    vol.commit()
    P("done")
