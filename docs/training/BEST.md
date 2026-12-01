# Best Supertonic Arabic model so far — 2026-11-27

The best working version of every part as of the night of 2026-11-27, before the 10-hour data run.
The user's ear: clearly better than every earlier version (no more fast speech, tags and emotions work),
but **not perfect yet**. Some robotic/echo artifacts remain, and some clips have a bad first moment that settles.

## Files

Same files in both places:
- Modal volume `supertonic-ar` → `/best/2026-11-27/`
- Local copy → `best/2026-11-27/`

| file | what it is | came from | size | sha256 (first 16) |
|---|---|---|---|---|
| `ttl.safetensors` | fine-tuned text-to-latent model: text encoder (`te.*`), vector estimator (`ve.*`), duration predictor (`dp.*`) | `/runs/ft_bot_v2/ttl.safetensors` (step 6000) | 282 MB | 467877C34C1833EB |
| `voice_style.json` | learned bot voice: `style_ttl` [1,50,256] + `style_dp` [1,8,16] | `/runs/ft_bot_v2/voice_style.json` | 0.3 MB | DA15A008D110C64E |
| `vocoder.safetensors` | fine-tuned OFFICIAL vocoder (same architecture/speed as stock, includes the latent stats) | `/runs/voc_bot_v1/voc_step15000.safetensors` | 97 MB | 761F77F8F61DFD51 |
| `encoder.safetensors` | audio → latent encoder v2 (only needed to make training data, not for TTS) | `/runs/enc_distill_v2/encoder_step30000.safetensors` | 98 MB | 8728ECD046BF9CE1 |

Still taken from stock Supertonic 3 (unchanged): `unicode_indexer.json`, `tts.json`, `cfg_tokens.safetensors`
(the CFG special tokens), and the `k_context` style keys, which are inside `ttl.safetensors` anyway.

## How to run it (PyTorch, as in `st_final.py`)

```python
st = ST3("cuda")                                   # st_common.py (also applies the speed patches)
sd = load_file("ttl.safetensors")
for name, m in (("te", st.te), ("ve", st.ve), ("dp", st.dp)):
    m.load_state_dict({k[len(name)+1:]: v for k, v in sd.items() if k.startswith(name + ".")})
st.voc.load_state_dict(load_file("vocoder.safetensors"))
vs = json.load(open("voice_style.json"))           # style_ttl / style_dp -> tensors with their dims
```

- **Settings:** `lang="ar"`, 8 flow steps, CFG 3.0, speed 1.0 (no extra slow-down needed), one sentence at a time.
- **Input text:** undiacritized. Tags go inline as text, the same as `train_text` in `batch-10h.jsonl`:
  - emotions: `<happy> <sad> <calm> <angry>`
  - events: `<laugh> <sigh> <breath> <gasp> <crying> <cough> <whispering> <short-pause> <long-pause>`
- **Dialect:** follows the words you write (MSA, Qatari, or mixed). There is no dialect switch.
- **ONNX export:** not done yet. The fine-tuned vocoder is a pure weight swap for `vocoder.onnx`.

## Scores

**Duration (`ft_bot_v2`):** predicted ÷ real on 64 held-out clips is **1.04**. The previous `ft_bot_v1` was 0.86, i.e. 14% too fast.

**Vocoder:** mel L1 of real bot clips through the vocoder versus the real recording (lower is better):

| vocoder | mel L1 |
|---|---|
| stock | 0.71 |
| **this one** | **0.41** |
| blue-codec's own decoder (reference) | ≈0.39 |

**Flow-matching loss (`val_fm`):** 0.344 (stock) → 0.105.

**Listening pages:**
- `final_ft_bot_v2_voc_bot_v1_15000/index.html` compares stock / v1 / v2 + stock vocoder / **v2 + new vocoder**.
- `final_ft_bot_v2_voc_bot_v1_2500/index.html` is the earlier vocoder checkpoint.

## Training recipe that produced it

- **Data:** `production-merged` bot clips: 1,414 clips (4.48 h; 1,350 train + 64 val), one male voice.
  Text is `train_text` with tags kept; audio is 48 kHz resampled to 44.1 kHz.
- **TTL:** `modal run --detach st_ft.py::train --data bot_v2 --run ft_bot_v2 --init-voice M1 --n-val 64 --steps 6000 --eval-every 1000 --frame-budget 8000`
  - Starts from stock weights.
  - lr 5e-5 for the model, 5e-3 for the style.
  - 10% unconditional batches.
  - Batched text with the `text_lengths` padding fix.
  - Speed: 0.27 s/it, about 28 min.
- **Vocoder:** `modal run --detach st_voc_ft.py --steps 15000 --eval-every 2500 --run voc_bot_v1`
  - GAN fine-tune: mel×45 + LSGAN (MPD + multi-res STFT discriminators) + feature matching ×2.
  - lr_g 2e-5, 1k discriminator warm-up, latent-noise augmentation.
  - Speed: about 1.3 h.

## Bugs fixed on the way (all needed to reproduce)

1. **Speed patch:** `st_common._patch_relpos()` vectorizes the PyTorch port's O(L²) Python loop in
   `_get_relative_embeddings`. Outputs are identical; it is about 1000× faster on long text.
2. **Padding patch:** `st_common.text_lengths` + the patched `SymmetricPad1d` make batched text encoder and
   duration predictor equal to single-sentence inference. Without it the model learned to speak about 14% fast
   and the text embedding was off by 39%.

## Rejected (and why)

| option | why it was rejected |
|---|---|
| Encoder v1 (`enc_distill_v1`) | fm_ratio 1.007, but it sounded worse than blue-codec on real audio (user's ear) |
| Swapping in blue-codec's decoder | noisy/buzzy on GENERATED speech (user's ear). The official vocoder is a fine-tune of it for TTL outputs |
| ClArTTS pilot (`ft_pilot_clartts`) | noisy LibriVox source; it learned classical i'rab |
| `ft_bot_v1` | padding bug: fast speech, robotic |

## Known remaining issues and planned next steps (2026-11-28, ~10 h of bot data)

- **Robotic/echo traces:** the vocoder learned from encoder latents, not from the TTL's generated latents.
  Planned fix: train the vocoder on "TTL-style" latents built by noising a real latent and letting the TTL
  denoise it, so they stay aligned to the real audio.
- **Bad onsets:** the causal vocoder rarely saw clip starts during training.
  Planned fix: `--start-p 0.25` (the user agreed).
- **Retrain on 10 h:**
  - TTL from stock, about 10k steps, pick the best checkpoint by ear.
  - Vocoder continued from `vocoder.safetensors`.

## 2026-11-29 — company voice (`/best/2026-11-29-company/`)
The user's own company voice. The rights are theirs; the source was 4.66 min of their recordings.
- Recipe:
  1. Seed-VC 44 kHz f0 model fine-tuned on the recordings: `/vol/vc_models/company_44k`.
  2. Settings F44d: auto-f0 off, +3 semitones, 50 diffusion steps, cfg 0.7.
  3. That model converted the whole bot set: 11.32 h incl. the focus hour.
  4. Supertonic TTL trained from stock on the converted set.
- `ttl.safetensors` + `voice_style.json`: `/runs/ft_company_v1` step 8000 (val_fm 0.076, dur_err 7.6%).
- `vocoder.safetensors`: the **bot** vocoder (voc_bot_v2@10000, same as 2026-11-28).
  - The vocoder fine-tuned on the converted audio (voc_company_v1) learned Seed-VC's echo/robotic artifacts;
    the user preferred the bot vocoder by ear.
- Known: some echo on emotional events (laugh, crying, whisper), inherited from the conversion.
  - Next: longer and cleaner source recordings (10+ min, 44.1/48 kHz), QC filtering, TTL init from the bot model.

## 2026-11-29 night — the user's picks (`compare_1129/index.html`)
- `/best/2026-11-29-bot/`: **current best bot voice.**
  - TTL `ft_bot_v4` step 9000, trained from stock on 11.32 h: the 10 h set + the focus hour on numbers / EBLA / التملك / places.
  - val_fm 0.1008, dur_err 8.3%. Bot vocoder voc_bot_v2@10000.
- `/best/2026-11-29-company-v2/`: **current best company voice.**
  - TTL `ft_company_v2` step 9000, trained on the converted set.
  - Seed-VC's dead-silent pauses were filled with the original bot clip's pauses (`st_vc.py::bot_pauses`).
  - val_fm 0.0781, dur_err 7.9%. Bot vocoder.
- Speech Studio serves these two plus Habibi (`config/tts.studio.json`).
- Note: the "tak tak" heard in every model was the browser player, which resampled each 0.2 s frame. Fixed in the UI.
