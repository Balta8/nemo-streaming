# Supertonic 3 → Arabic (MSA) + Qatari fine-tune

## Goal
Fine-tune **Supertonic 3** (Supertone, ~99M params, 44.1 kHz, char-level TTS, flow matching) so it speaks
good **Modern Standard Arabic**. Then add a **light Qatari layer** trained on the user's own ~2 h of
Qatari recordings. The user wants **one step at a time**: finish the current step, then decide the next.

## Where things run
- **All compute is on Modal.** The user's account and profile is `ahmedbalta10`. The local machine has no GPU and no
  usable Python, so don't try to run models locally.
- Modal CLI is installed via `uv tool install modal`. Executable: `~/.local/bin/modal.exe`.
  Before calling it from PowerShell, set `$env:PYTHONIOENCODING="utf-8"` (Arabic output).
- **Volume `supertonic-ar`** (mounted at `/vol` in every script):
  - `repos/`: upstream code. supertonic (official, archived), yentur-v3-pytorch, masab009-training,
    blue-codec, ori-training.
  - `hf/supertonic-3/`: official ONNX + voice_styles. Pinned revision `aafc6e32416a594460b32413efc49d7fe4ce6d46`.
  - `hf/omeryentur-v3-pt/`: PyTorch safetensors of Supertonic 3, exact port.
  - `hf/blue-codec/`: blue-codec weights. Its encoder is used only as an init.
  - `pairs/shard_XXX.pt`: synthetic (wav int16, true latent x1 [144,L], text, lang, voice mix) pairs.
    `shard_000` is the validation shard.
  - `runs/`: training outputs. `runs/ported` = masab009 port (not used), `runs/enc_distill_v1` = encoder run.
  - `out/`: test outputs (baseline, codec round trips, parity wavs).
- The user has other Modal volumes (`habibi-finetune-data`, `tts-pipeline-data`, `omnivoice-arabic-ft`, …).
  **Don't read or use them without asking.**

## ⭐ CURRENT STATE (2026-12-01) — read this first
**Live product.** Speech Studio (`~\Desktop\nemo\nemo-streaming`, branch `feat/tts-studio`,
NOT committed) is deployed on Modal: <the deployed URL (see modal app list)> (UI `/#tts`).
- STT: `hf://ahmedbalta/arabic-asr-streaming-v3`.
- TTS: three models from `config/tts.studio.json`.
- Open, with no API key (the user's choice). It scales to zero after 5 min.
- The user once removed the app from Modal. Redeploy with
  `cd nemo-streaming; modal deploy deploy/modal_app.py`, then stop old containers with `modal container stop -y <id>`.

| studio id | what | frozen at (volume `supertonic-ar`) |
|---|---|---|
| `sada-bot` (default) | Supertonic bot voice, TTL `ft_bot_v4`@9000, 11.32 h (10 h + focus hour) | `/best/2026-11-29-bot/` |
| `sada-company` | Supertonic company voice, TTL `ft_company_v2`@9000 (converted data, bot pauses) | `/best/2026-11-29-company-v2/` |
| `habibi-bot` | Habibi (F5-TTS) bot fine-tune, 10,580 updates, speed 0.9, nfe = steps×4 | `/habibi/` (from volume `habibi-bot-ft`) |

- **Vocoder.** Both Supertonic models use the BOT vocoder (`voc_bot_v2`@10000).
  The vocoder fine-tuned on converted audio (`voc_company_v1`) learned Seed-VC's echo, so the user rejected it.
- **Hugging Face, all private:**
  - Models: `ahmedbalta/supertonic-arabic-sada`, with folders 2026-11-27, 2026-11-28, 2026-11-29-company (v1),
    2026-11-29-bot, 2026-11-29-company-v2 and BEST.md. Also `ahmedbalta/habibi-tts-arabic-bot`.
  - Datasets: `ahmedbalta/bot-voice-arabic-tts` (3,684 clips, 11.36 h, metadata.csv) and
    `ahmedbalta/company-voice-arabic-tts` (the same clips in the company voice).
- **Data:**
  - `ChatGPT/tts/production-merged` holds all bot audio (10 h + the 438 focus-hour clips).
  - On Modal: `/real/bot_raw`, `/real/batch-10h.jsonl`, `/real/focus-1h.jsonl`, `/real/company_raw` (raw VC),
    `/real/company_raw_bp` (VC + bot pauses).
  - Prepped sets: `/ft/bot_v3.pt`, `/ft/company_v2.pt`. `/ft/bot_v2.pt` is the older 10 h set.
- **Voice-profile pipeline (proven once, on the company voice):**
  1. ~5 min of target audio.
  2. Fine-tune the Seed-VC 44 kHz f0 model (`st_vc.py`), settings F44d.
  3. `convert_all` → all 3,684 bot clips, 41 min on 10 GPUs.
  4. `bot_pauses` (fill Seed-VC's dead-silent pauses).
  5. `prep_bot --raw … --out …`.
  6. `st_ft.py::train` (10k steps, ~45 min).
  7. Bot vocoder.
  - Known limits: some echo on emotional events, which comes from the conversion. Better source audio
    (10+ min, 44.1/48 kHz) is the next lever.
- **Open / not done:**
  - Commit `feat/tts-studio`.
  - API key lock, before anyone outside the team gets the link.
  - Productize the voice-profile pipeline: upload → automatic profile.
  - Optional: Habibi retrain on 11.3 h.
- **Lessons from 2026-11-29:**
  - A "tak tak" heard in EVERY model was the browser player. It resampled each 0.2 s frame, so the
    AudioContext now runs at the stream rate with sample-aligned starts.
  - The `prep_bot` default output overwrites `bot_v2.pt`: always pass `--out`.

## (history) BEST of 2026-11-27: see `BEST.md`
- TTL `ft_bot_v2` + voice `voice_style.json` + fine-tuned vocoder `voc_bot_v1` step 15000 (+ encoder v2 for data).
- Frozen copies are on the volume at `/best/2026-11-27/` and locally at `best/2026-11-27/`
  (ttl / voice_style / vocoder / encoder; hashes in BEST.md). Never overwrite that folder: put new bests in a
  new dated folder.

## Scripts (run from this folder: `modal run <script>.py`)
| file | what it does |
|---|---|
| `st_common.py` | Shared code. `ST3` class = exact PyTorch Supertonic 3 (vocoder, DP, text encoder, VE + CFG), `to_x144` latent mapping, `fm_loss`, mel losses |
| `st_setup.py` | Clones repos + downloads weights into the volume; inspects tts.json / unicode indexer |
| `st_baseline.py` | Official ONNX on Arabic test sentences → Whisper-large-v3 CER |
| `st_parity.py` | PyTorch (yentur) vs ONNX per-module parity; runs masab009 port verify |
| `st_codec.py` | Checks whether blue-codec's encoder matches the official latent space |
| `st_gen.py` | Generates synthetic (audio, true latent) pairs from Wikipedia sentences in 31 langs (≈1/3 Arabic) |
| `st_train_enc.py` | **Next to run.** Distills the missing audio→latent encoder |
| `st_bench.py` | CPU streaming benchmark (TTFA / RTF, 3-word first chunk vs sentence, steps 8/5/4, threads 1–8) |

Local folders: `baseline_audio/`, `codec_audio/`, `bench_audio/` = wavs for listening. `_ext/` = local copies of
upstream code for reading only. `*.log` = run logs.

Modal account limit: **10 GPUs at once** (all A10G during generation). CPU jobs don't count toward it.

## Key facts established (2026-11-24)
- **Baseline already good:** MSA CER ≈ 0–0.8% without tashkeel (Whisper-large-v3, voices M1/F1).
  Fully diacritized input is slightly *worse* (CER ~1–2%) and ~20% slower → train on undiacritized
  or lightly diacritized text.
- **Numbers are broken** ("2024"→"2020", "350"→garbage). This needs an Arabic number-to-words text
  normalizer before the model, not training.
- Unicode indexer covers all Arabic letters after NFKD (أ إ آ ؤ ئ decompose to base + U+0653–0655).
  No vocab change is needed. The official preprocessing wraps text as `<ar>…</ar>`.
- **Training base = yentur/supertonic-v3-pytorch modules + omeryentur safetensors.** It's exact vs ONNX
  (corr 1.000000, wav maxdiff 1.2e-4), all keys load. The VE returns velocity. ONNX step =
  `x + (vc + cfg*(vc - vu))/steps`, cfg=3, t = step/steps. Uncond = cfg_tokens (text/style-key/style-value).
- **Don't use masab009's ported weights.** Its VE text cross-attention isn't ported (maxdiff 6.9) and the text
  encoder is off (0.59). Its training logic/losses are OK to borrow.
- **The official release has no encoder (audio→latent) and no style encoder.** blue-codec's encoder is in a
  different latent space: FM loss 0.25 vs 0.10 on true latents (worse than a wrong-sentence latent at 0.14).
  So we distill our own encoder (current step).
- Latent mapping: raw 24-ch @86 Hz → `(z - latent_mean)/latent_std` → compress ×6 → ×`normalizer_scale` (0.25)
  = the 144-ch latent the VE/vocoder use (`ST3.to_x144`).
- Voices = precomputed style tensors (`style_ttl` [1,50,256], `style_dp` [1,8,16]). A new voice (e.g.
  Qatari) can come from style inversion (kdrkdrkdr/supertonic.embed etc.), but that only changes timbre.
  The accent needs weight fine-tuning.
- License: weights OpenRAIL-M (fine-tuning allowed; derivatives carry the use restrictions). Many Gulf
  datasets are CC BY-NC → not usable commercially.

## Streaming / speed (CPU benchmark, 2026-11-24, Modal CPU = weak, treat as worst case)
- Generation is non-autoregressive per chunk (DP → whole-chunk latent in N steps → vocoder), so streaming =
  chunk-level. The official chunker splits sentences at ≤300 chars.
- 8 threads, Arabic paragraphs, median TTFA: whole first sentence @8 steps **3.27 s**. First chunk = 3 words
  (ending with "،" so the preprocessor doesn't add a period) @8 steps **0.74 s**, @5 steps 0.49 s, @4 steps 0.41 s.
  RTF ≈ 0.26–0.28 @8 steps, 0.15 @4 steps. Threads 4→8 gives little; 2–4 cores per stream is enough.
- **Gotcha:** a 3-word first chunk is ~2.1 s of audio. If chunk 2 is the rest of a long sentence (~10 s audio),
  it takes ~2.9 s to synthesize → audible gap. Use growing chunks (3 words → ~8–10 words → sentences);
  at 8 steps chunk 2 must be ≲7 s of audio.
- Open: the user is to listen to `bench_audio/bench/*` (is the 3-word cut audible? is 4-step quality OK?).
  GPU benchmark still pending (no free GPU at the time).

## Status at end of 2026-11-24 (stopped here at the user's request; resume next session)
- Done: setup, baseline, PyTorch parity, blue-codec check, CPU streaming benchmark, CLAUDE.md.
- **Synthetic pairs: done.** `pairs/shard_000..045.pt` = 46 × 500 = **23,000 utterances, 40.1 h** (31 langs,
  ~1/3 Arabic, ~11–13 min per shard on A10G). The first attempt crashed on Wikipedia chars missing from the indexer
  (id −1 → CUDA index assert); fixed in `ST3.text_ok`. Wikipedia sentences are cached in `/vol/texts/`.
- **2026-11-26 smoke test passed** (`--steps 200 --eval-every 100 --max-shards 3 --run smoke`, no code changes
  needed): fm_ratio 2.45 → 1.78 → **1.59**, human_melL1 0.92 → 0.68 → **0.67**, corr 0.65 → 0.77,
  0.06–0.17 s/it on A100 (30k steps ≈ 1–1.5 h). The torchaudio "all zero mel filterbank" warning is harmless.
- **2026-11-26 full run STARTED** (`modal run --detach st_train_enc.py`, run `enc_distill_v1`, app
  `ap-XBNoGz0Zhwjnhg7KdAmMJh`): 22,500 train utts (39.2 h), 46 shards loaded in 115 s, step-0 eval matches the
  smoke test. Evals every 2,500 steps; checkpoints `/vol/runs/enc_distill_v1/encoder_{last,best}.safetensors`.
  Local log: `full.log`.
- **2026-11-26 full run DONE (~35 min of training).** fm_ratio 2.45 → 1.29 (2.5k) → 1.06 (10k) → **1.007 best @25k**
  (1.012 @30k); corr 0.65 → 0.990. human_melL1 0.92 → **0.532 best @5k**, then drifts up to 0.58 (a slight
  over-fit to the synthetic voices; still far below the 0.92 start). `encoder_best` = step 25k (chosen by
  fm_ratio). If real-audio quality matters more, re-run saving a checkpoint at about 5k, or add real-audio loss.
- **2026-11-26 real-Arabic round trip (`st_roundtrip.py`, A10G)**: listening page in `roundtrip_audio/index.html`
  (orig / before = blue-codec / after = ours). The mel L1 results are MIXED:
  - ClArTTS (studio, 1 speaker): better on 2 clips (1.16→0.86, 1.13→0.79), equal on 3.
  - FLEURS ar_eg (16 kHz, many speakers): 3 better, 2 worse. This metric is unreliable for 16 kHz sources
    because the empty band above 8 kHz inflates log-mel error.
  - Instinct bot clips (48 kHz TTS): worse on all 4 (about 0.77 → 0.88).
  - Mean 1.100 → 1.075. Conclusion: the encoder is now in the TTL's latent space (fm_ratio 1.007), but it
    over-fit to Supertonic's own voices and does not yet reconstruct out-of-domain real audio better.
- **The user's ear verdict on v1: "before (blue-codec) was much better", so v1 is rejected.** The mel L1 metric
  did not match the ear. Judge by listening.
- **Encoder v2 (2026-11-26):**
  - `st_real.py` built real sets in `/vol/real/`: clartts 9,500 clips / 11.2 h, fleurs 2,067 clips / 5.8 h
    (16 kHz, band-limited loss), bot 651 clips / 1.8 h (uploaded to `/real/bot_raw`; eval ids held out).
  - The trainer gained `--real/--real-batch/--lat-w/--real-w/--stft-w/--save-all`.
  - Smoke test with lat_w=1: real mel improved fast (clartts 0.99→0.66) but fm_ratio stalled (2.45→2.42),
    so the full run uses lat_w=5.
  - Full run `enc_distill_v2` (A100, init blue-codec, 16 synthetic + 16 real, lr 1e-4) STARTED, log `full_v2.log`.
    Checkpoints `encoder_step{N}` and eval wavs `eval_wavs/` are saved every 2,500 steps. Pick the step by ear.
  - **v2 DONE (~50 min, 0.095 s/it).** fm_ratio 2.45 → 1.59 (2.5k) → 1.49 (10k) → 1.42 (30k), compared with
    v1's 1.007. Real mel L1 (clartts / fleurs / bot / mean): blue 0.99/1.11/0.77/0.97, v2@30k
    0.46/0.57/0.69/0.56, v1 0.89/1.42/0.88/1.08. Real audio plateaus by about 2.5k–10k steps.
  - Listening page: `listen_enc_distill_v2/index.html` (`st_listen.py`, steps 2500/17500/30000).
    **Awaiting the user's ear.**
  - Trade-off to decide after listening: v2 is good on real audio, but its latents are less Supertonic-like
    (1.42 vs 1.0). Options: (a) use v2 and let the fine-tune absorb the gap; (b) v3 = continue from v2 with a
    higher lat_w (e.g. 10–20) and watch real mel L1.
- **User on v2: "better, but noise is still audible."**
- **Noise diagnosis (`st_oracle.py`, page `listen_oracle/index.html`).** "oracle" = the latent optimised
  directly (Adam, 600 iters, from the v2 latent) through the frozen official vocoder, i.e. the best any
  encoder could do. Mean mel L1 per group:

  | group   | v2   | oracle | blue enc + blue's own decoder |
  |---------|------|--------|-------------------------------|
  | bot     | 0.69 | 0.53   | 0.39                          |
  | clartts | 0.46 | 0.40   | 0.32                          |
  | fleurs  | 0.57 | 0.40   | 0.38                          |

  Both stages lose quality: the encoder (v2 → oracle) and the official vocoder's ceiling (oracle → blue-own),
  the latter mostly on the bot voice. The likely fix is to **fine-tune the official vocoder** on real Arabic
  audio from our encoder's latents (GAN fine-tune, new discriminators). That also absorbs encoder error, and
  every TTS output goes through the vocoder anyway. Awaiting the user's ear on oracle vs blue-own first.
- **User's ear on the noise page:** blue enc + blue's own decoder is the best. Some originals (FLEURS,
  ClArTTS) are noisy themselves, so judge "closeness to original"; the clean bot clips are the real test.
- **Decoder benchmark (`st_bench_dec.py`, Modal CPU 8 vCPU) and weight check (`st_cmp_dec.py`):**
  - Blue's decoder and the official vocoder have the SAME architecture (ConvNeXt, 25.34M params) and the same
    CPU speed (RTF ≈0.06 @1 thread, ≈0.017 @4, ≈0.013 @8; ONNX official is similar).
  - Weights: 70 tensors match by name (blue wraps convs as `*.net.*`); median rel diff 4%, max 13% (largest in
    the early blocks). So **the official vocoder is a fine-tune of blue's decoder**, probably adapted to the
    TTL's generated latents, which cost it reconstruction quality on real-audio latents.
  - Blue chunked (2 s) vs full decode differ by 11% relative at the chunk edges (causal input projection).
- **Implication:** blue's decoder is a drop-in replacement (same speed; official normalization + blue core
  weights). Open question before choosing: how does blue's decoder sound on TTL-GENERATED latents?
  Next test: synthesize Arabic with the stock TTL, decode with official vs blue, and listen.
- **Decoder test on GENERATED speech (`st_dec_tts.py`, page `listen_dec_tts/index.html`).**
  - Six stock-Supertonic Arabic sentences (voices M1/F1/M3/F3/M2/F2, 8 steps), each decoded by the official
    vocoder, by blue weights transplanted into the official module, and by a 50/50 weight blend.
  - Transplant key map: `.net.`→`.`, `final_norm.norm.`→`final_norm.`, `head.X`→`head_X`. All tensors map
    with no shape mismatches; the official latent stats are kept. So a blue vocoder.onnx is a pure weight swap.
  - **User's ear: official is BEST on generated speech.** Blue weights give strong noise/buzz; the 50/50 blend is
    OK but has noise at the very end of each sentence (the same buzz as blue, weaker).
  - **Conclusion:** Supertone fine-tuned the decoder to clean up TTL-generated latents; blue's decoder was never
    trained on them (the trailing-silence latents are the worst). **Keep the official vocoder. Blue-decoder
    route dropped.** The round-trip noise matters only via the training targets. If the fine-tuned TTL still
    sounds noisy, the fix is the Supertone recipe: GAN fine-tune of the OFFICIAL vocoder on our TTL's
    generated latents plus real audio.
- **Pilot Arabic TTL fine-tune (`st_ft.py`, user approved 2026-11-26):**
  - `st_ft.py::prep` encoded ClArTTS with encoder v2 step30000 into `/vol/ft/clartts_v2.pt` (9,500 clips,
    11.07 h, text undiacritized, 0 rejected). The last 100 clips are val.
  - `st_ft.py::train` trains te + ve + dp (the k_context style keys stay frozen) plus a learnable new-speaker style
    (init M1). FM loss + log-L1 duration, 10% uncond batches (CFG tokens), lr 5e-5 / style 5e-3, batch 32.
  - Smoke (200 steps): val_fm 0.147 → 0.088, dur_err 23% → 9.6%. Slow: **1.5 s/it on A100** (profile later).
  - Pilot `ft_pilot_clartts` started: 5,000 steps (~2 h), eval and samples every 1,000 in
    `/vol/runs/ft_pilot_clartts/samples`. When done, build the page:
    `modal run st_listen_ft.py --run ft_pilot_clartts --steps 0,1000,3000,5000`. Outputs `ttl.safetensors` +
    `voice_style.json`.
  - **Pilot DONE.** val_fm 0.147 → 0.076 (1k) → 0.071 (5k); dur_err 23% → 7.8%, mostly gained by 1k.
    `ttl.safetensors` + `voice_style.json` are in `/vol/runs/ft_pilot_clartts/`. The local client dropped at
    step 900, but the detached run finished. Poll `/runs/<run>/log.txt` with `modal volume get` if that happens.
  - Pages: `listen_ft_pilot_clartts/index.html` (ref vs steps 0/1k/3k/5k) and
    `compare_ft_pilot_clartts/index.html` (`st_compare.py`: 10 out-of-domain sentences, 5 from the user's dataset
    and 5 new, stock M1 vs fine-tuned). Awaiting the user's ear.
  - Side finding: some `msa` rows in `batch-10h.jsonl` contain Gulf words (تقدر، بكرة، تسوي، معانا) that the
    generator's MSA filter misses.
  - **User's ear on the pilot:** the model clearly learned and speaks, but it picked up ClArTTS's classical
    i'rab (case endings the user doesn't want) and quality dropped after the fine-tune (noisier than stock).
    Likely cause: ClArTTS is a noisy LibriVox recording. The clean bot data will tell whether the data or the
    encoder/vocoder is to blame.
- **NEXT: bot-data fine-tune, planned for the night of 2026-11-26 (user's go-ahead; expect ~4 h of clips by then).**
  - Supertonic 3 has built-in expression tags written inline as text (`<laugh>`, `<breath>`, `<sigh>`, …
    10 total; the full list is not in our docs). Our train_text uses the same names, so we **train WITH
    tags and events** (user's call). Emotions and other events are learned as new inline tags.
  - Dry run on 2026-11-26 (802 clips): `prep_bot` saved 728 train + 64 val (2.44 h); 10 clips over 30 s
    were skipped, so max_sec was raised to 40 (longest clip is 37.1 s; user asked to keep them all); 0 text rejections (tags and Latin pass the indexer). Events in train: breath 65, short-pause 48,
    sigh 37, whispering 32, gasp 20, laugh 20, crying 19, long-pause 17, cough 8. Median f0 117 Hz, so the
    voice is male: use `--init-voice M1`.
  - **Runbook (run from the supertonic-arabic folder):**
    1. `powershell -ExecutionPolicy Bypass -File upload_bot.ps1` uploads only the new finished clips plus
       batch-10h.jsonl (tracking file `bot_uploaded.txt`).
    2. `modal run st_ft.py::prep_bot` rebuilds `/vol/ft/bot_v2.pt` and prints `--n-val` and `--init-voice`.
    3. `modal run --detach st_ft.py::train --data bot_v2 --run ft_bot_v1 --init-voice M1 --n-val <N>
       --steps 8000 --eval-every 1000` (≈1.5 s/it → ~3.3 h). Starts from STOCK weights, not the pilot.
       Samples include the 6 TAGGED sentences.
    4. Afterwards: `modal run st_listen_ft.py --run ft_bot_v1 --steps 0,1000,4000,8000` and
       `modal run st_compare.py --run ft_bot_v1 --tags` (adds tag, Qatari, and mixed sentences).
       If the local client drops, poll `/runs/ft_bot_v1/log.txt` with `modal volume get`.
- **2026-11-26 night: bot fine-tune `ft_bot_v1`.**
  - Data: `production-merged` (1,414 clips, 4.48 h; 1,114 overlap byte-identical with production-10h).
    `upload_bot.ps1` now reads production-merged. `prep_bot` used all 1,414 (1,350 train + 64 val, 0 skipped).
    Events in train: breath 137, short-pause 92, sigh 66, whispering 53, gasp 44, long-pause 39, crying 35,
    laugh 32, cough 13.
  - **Speed bug found and fixed.** The first launch ran at more than 25 s/it and was stopped. The yentur port's
    `_get_relative_embeddings` (RelPosAttention in the text encoder, and the DurationPredictor) built an LxL
    table with a Python double loop: about 2M tiny `zeros` ops per step, quadratic in text length.
    `st_common._patch_relpos()` (run from `_paths()`) replaces it with a vectorized lookup. Parity is exact
    (0 diff); te went 14.5 s → 0.014 s and dp 7.4 s → 0.008 s on 399-token texts. This also slowed the
    ClArTTS pilot.
  - Trainer additions: `--frame-budget` (length-bucketed batches), `--skip-eval0`, and `st_ft.py::profile`.
  - Relaunched with `--frame-budget 8000 --steps 8000 --eval-every 1000`: **0.27 s/it at B=32, about 36 min**.
  - **DONE.** val_fm 0.344 → 0.109 (1k) → ~0.105 flat from 2k to 8k. dur_err 17.2% → 7.9% (1k), then
    ~9.3–9.8%. No val-loss rise, so no clear overfitting; the duration predictor may overfit slightly.
    Only the final (8k) weights were saved for this run. Retraining to 1k takes about 5 min if the ear prefers
    it. From now on the trainer saves `ttl_step{N}.safetensors` + `voice_style_step{N}.json` at every eval.
  - Pages: `listen_ft_bot_v1/index.html` (bot reference recordings vs steps 0/1k/4k/8k; texts are 4 val clips,
    4 modern MSA, 6 TAGGED) and `compare_ft_bot_v1/index.html` (17 out-of-domain sentences, stock M1 vs
    the 8k model). Awaiting the user's ear.
- **User's ear on ft_bot_v1:** pronunciation is right, and tags and emotions WORK, BUT the voice is robotic,
  with a "repeating in the background" echo and noise, and it speaks fast.
  - `st_diag_ft.py`: predicted/real duration = **0.86** single-sentence (83% too short), but 1.04 when batched.
    `st_diag_ft.py::dpcheck`: the stock dp is ~invariant (2%), the fine-tuned dp is off by up to 39%.
  - **Root cause:** `SymmetricPad1d` (replicate pad) in te/dp ConvNeXt blocks. In a padded batch, a short
    sentence's edge sees zeros instead of its last token. Even the stock te differs 13% batched vs single;
    ft_bot_v1 differs 39% (te AND dp). The model learned a train/inference mismatch.
  - **Fix:** `st_common.text_lengths(lens, max_len)` context + patched `SymmetricPad1d.forward` fill each
    sentence's padded tail with its last frame before padding. `st_ft.py::padcheck`: batched+fix vs single gives
    emb 1.6e-3 and dur 7e-5 (plain batch: 0.39 / 0.39). `train()` now uses it in `text_side()`. (Per-sentence
    te/dp was correct but slow at 2.7 s/it, so it was dropped.) Eval also logs `dur_ratio`.
  - **Robotic sound:** likely the stock vocoder on our encoder-v2 latents (the bot was the worst group in the
    oracle test; even the optimal latent through the stock vocoder isn't clean), plus possibly the te mismatch.
- **Running 2026-11-27 (night):**
  - `ft_bot_v2`: TTL with the padding fix, 6,000 steps, frame-budget 8000, 0.27 s/it (~28 min). Saves
    `ttl_step{N}`.
  - `voc_bot_v1` (`st_voc_ft.py`): GAN fine-tune of the OFFICIAL vocoder on bot clips (encoder-v2 latents →
    real audio). New MPD (2,3,5,7,11) + multi-res STFT discriminators; mel×45 + LSGAN + FM×2; lr_g 2e-5,
    lr_d 2e-4, 1k D warm-up, latent-noise aug; vocoder kept in eval mode (BatchNorm). Smoke (300 steps):
    held-out bot mel L1 0.71 → 0.47. Full run: 15k steps, eval/save `voc_step{N}` every 2.5k, ~1.3 h.
  - When both finish: `modal run st_final.py --ttl-run ft_bot_v2 --voc-run voc_bot_v1 --voc-step 15000`
    (stock / v1 / v2 + stock voc / v2 + new voc, plus held-out clips through both vocoders).
- **2026-11-27 results so far:**
  - `ft_bot_v2` DONE: val_fm ~0.104 (same as v1); **dur_ratio (single-sentence-consistent) 0.96–1.04**, so the
    fast-speech bug is fixed. Weights `ttl_step{1000..6000}` + final.
  - `voc_bot_v1`: held-out bot mel L1 stock 0.71 → 0.433 (2.5k) → 0.415 (5k) → 0.416 (7.5k), plateauing.
  - Early page `final_ft_bot_v2_voc_bot_v1_2500/index.html`. User: v2 + new vocoder is **clearly better than
    before but not perfect**; some clips have a **bad onset (first part) that settles later**.
  - Onset cause (hypothesis): the vocoder is causal, and training segments almost always had real left context.
    At inference a sentence starts with none. `st_voc_ft.py` gained `--start-p` (a share of WHOLE batches taken
    from clip starts with no context), `--init <run>/voc_step<N>` and `--ttl-step`.
  - `voc_bot_v1` DONE: mel L1 0.71 → 0.415 (10k) → 0.410 (12.5k) → 0.412 (15k). Final page:
    `final_ft_bot_v2_voc_bot_v1_15000/index.html`.
  - **User decision (2026-11-27):** stay with v1 for now; do NOT retrain the encoder. ~10 h of bot data is
    expected on 2026-11-28. Then: upload, `prep_bot`, and retrain TTL (~40 min) + vocoder (~1.3 h) in parallel.
    Ask the user whether to include `--start-p 0.25` (the onset fix) in that vocoder run.
- **2026-11-28: the 10 h run.**
  - Data: `production-merged` = 3,246 clips, 10.38 h, all matched to batch-10h.jsonl (234 rows have no audio).
  - Breakdown by hours:
    - variety: mixed 45% / msa 28% / qatari 27%
    - emotion: ~2 h each
    - English: 50/50
    - length: long 3.8 h, medium 6.0 h, short 0.6 h
    - events: breath 323, short-pause 202, whispering 133, sigh 120, gasp 102, long-pause 95, crying 89,
      laugh 87, cough 36
  - Uploaded 1,832 new clips (1.9 GB at ~0.64 MB/s ≈ 50 min).
  - `prep_bot` → `/vol/ft/bot_v2.pt`: 3,181 train + 64 val (10.35 h); 1 text rejected (Arabic semicolon ؛).
    **NOTE: bot_v2.pt was OVERWRITTEN.** The 4.48 h version behind /best/2026-11-27 is gone; the clip list is
    the first 1,414 of production-merged.
  - Running:
    - `ft_bot_v3`: TTL from stock, 10k steps, eval every 1k, frame-budget 8000, ~0.25 s/it.
    - `voc_bot_v2`: init voc_bot_v1/voc_step15000, `--start-p 0.25` (onset fix), 10k steps, eval every 2.5k.
      Its gen samples come from ft_bot_v2.
  - **DONE.**
    - `ft_bot_v3` val_fm: 0.343 → 0.104 (2k) → **0.1017 (8k–9k)**; dur_ratio 1.02–1.05; best dur_err 7.7% @7k.
      Weights `ttl_step{1000..10000}`.
    - `voc_bot_v2` (new val set; the stock vocoder scores 0.711 there): init 0.418 → **0.392 (2.5k)** → 0.397
      (5k/7.5k) → 0.399 (10k).
  - A/B page (`st_vs.py`): `vs_2026-11-27_vs_ft_bot_v3_9000_voc_bot_v2_10000/index.html`. Columns:
    stock / BEST 11-27 / v3 TTL + best vocoder / v3 + voc_v2. Awaiting the user's ear. If better, freeze it as
    `/best/2026-11-28/`.
- **2026-11-28: product direction.** The user wants one professional project combining their STT service
  (`~\Desktop\nemo\nemo-streaming`: FastAPI, provider contract, validation, 24 tests,
  Modal deploy) with TTS (streaming plus full per-chunk metrics) and voice cloning (profile built once, stored
  server-side). Unified UI in the sea palette.
  - The approved plan is in this session. UI v2 (design preview) is at
    https://claude.ai/artifact/DpWZFcYBgq7wCyNZ5wvg2R
  - **Voice-cloning test (`st_clone.py`, page `clone_test/index.html`).** Style inversion: optimise style_ttl and
    style_dp with the TTL frozen (FM loss on the encoder-v2 latent of the reference + log-duration loss), 400 Adam
    steps at lr 0.01, 8 t-samples per step.
    - **Build time 15–18 s per profile on A10G.**
    - Voices: ClArTTS male 15 s, FLEURS female ~10 s (no FLEURS male clip passed the filters), and a control
      generated with preset F3. Each was done on the stock and the fine-tuned setups.
    - Control: the inverted style's cosine to the true F3 is 0.38, versus 0.97 at the mean-style start. The style
      space is not identifiable, so judge by ear.
    - Awaiting the user's ear.
  - **User's ear on cloning: "very bad."** Style inversion goes off-manifold; the control does too. Cloning is
    parked. The user still needs it for clients later. Options: a zero-shot cloning model as a separate provider
    (instant), or a per-voice fine-tune (pro, 30–60 min of audio).
  - **Presets test (`st_presets.py`):** "our model + our vocoder" is the best for the presets too; female presets
    sound best. So all 10 presets are served on our model.
  - `/best/2026-11-28/` frozen: ft_bot_v3 step 9000 TTL + style, voc_bot_v2 step 10000, encoder v2.
- **Speech Studio backend (repo nemo-streaming, branch `feat/tts-studio`, NOT committed):**
  - Package renamed stt_service → speech_service. New `tts/` (types, text, base, providers, registry,
    service), `engines/supertonic.py`, `api/tts_routes.py`: GET /v1/tts/providers, POST /v1/tts/speech (WAV +
    X-TTS-* timing headers), WS /v1/tts/stream (start / chunk JSON + PCM / done; cancel; errors keep the
    connection open).
  - Configs `config/tts.example.json` (sada-1127 + sada-1128, voices) and `tts.dummy.json`; tests
    `tests/test_tts.py` + conftest. **60/60 pass** locally via
    `uv run --python 3.13 --with-requirements requirements-dev.txt -- python -m pytest -q`.
  - `deploy/smoke_tts.py`: real engine on an L4. First chunk 323–367 ms, RTF 0.08–0.10.
  - modal_app.py mounts TTS_MODAL_VOLUME at /tts; the app name is kept so the URL doesn't change.
  - **UI done**: `speech_service/ui/index.html` ("استوديو صدى", sea palette, 4 tabs). It ports all the old STT live
    and file logic and adds real TTS over WS with WebAudio playback, the pearl driven by an AnalyserNode, client
    TTFA, stalls, a timeline, a chunk table, history, WAV download, compare mode, and a voices list (cloning
    shown as "coming"). Tested locally against the dummy providers in the browser pane with no console errors.
    README updated. Tests still 60/60.
  - **DEPLOYED 2026-11-28:** <the deployed URL (see modal app list)>
    - **Unauthenticated, by the user's choice.**
    - Local `.env` (gitignored): STT_MODEL=hf://ahmedbalta/arabic-asr-streaming-v3/model.nemo,
      STT_MODAL_SECRETS=huggingface-secret, TTS_MODAL_VOLUME=supertonic-ar,
      TTS_PROVIDERS_FILE=config/tts.example.json.
    - Bug fixed: modal_app ignored `.env` silently (no python-dotenv in the local modal tool env), so the first
      deploy ran the NVIDIA base STT and no TTS. It now uses a built-in .env reader.
    - After a redeploy, the old warm container keeps serving: `modal container stop -y <id>`.
    - TTS stream now sends ~0.2 s PCM frames.
    - Measured from Egypt: WS RTT 234 ms (us-east). TTS server first chunk ~200–220 ms, but client TTFA ~0.9 s
      (was 1.12 s before framing). The remaining cost is network/region; a closer Modal region would help.
    - Nothing is committed (branch feat/tts-studio).
- **2026-11-28 later:**
  - TTS digits → words (`speech_service/tts/numbers.py`) and longer chunks (min 10 words) with one seed per request.
  - **Root cause of "voice changes suddenly":** the user tested the PRESET voices. Our fine-tune (10 h, single
    bot voice) forgot them and drifts toward the bot voice on long text. Fix options: serve presets from the stock
    model, or a multi-voice "rehearsal" fine-tune (stock-generated data per preset + bot data).
  - **OmniVoice** (k2-fsa, 0.6B, zero-shot cloning, Arabic arb/afb) was researched. Weights are **CC-BY-NC**
    (model card line 783); the user disputes this. Not tested.
  - **Habibi-TTS (F5-TTS)**, the user's earlier project (`Desktop/nemo/habibi-tts`, volumes habibi-weights /
    habibi-finetune-data):
    - Specialized MSA is **Apache 2.0** (SAU/UAE/unified are NC).
    - The user's Qatari fine-tune is `habibi-weights/QTR/model_last.pt`.
    - Comparison `st_habibi.py` → `habibi_test/index.html`: bot voice vs Supertonic, emotion via reference clip,
      cloning (ClArTTS / FLEURS refs), long text.
    - Speed on A10G, per short sentence: nfe32 ~1.3–1.7 s, nfe16 ~0.65 s (RTF 0.15–0.38). Supertonic: ~0.2 s.
    - Awaiting the user's ear.
  - **User's verdict:** Habibi clones better, but Supertonic (ours) has better quality and calm pacing with
    natural pauses; Habibi talks fast. Speed test (`st_habibi_speed.py`): the user picked **speed 0.9**.
  - **Found:** Habibi's MSA vocab has NO Arabic punctuation (، ؛ ؟ were read as spaces, so no pauses). Map them to
    , , ? (Latin) in training AND inference.
- **Habibi bot fine-tune `st_habibi_ft.py` (volume `habibi-bot-ft`):**
  - Base: Specialized MSA. Data: 3,159 bot clips (9.97 h, 24 kHz, 64 val ids held out).
  - Tags → private-use chars U+E000.. (13 tags), appended to the vocab (2666 → 2679).
  - text_embed rows added in `/out/pretrained_ext.safetensors` (2667 → 2680).
  - F5 quirks: prep needs data/Emilia_ZH_EN_pinyin/vocab.txt; prep takes the csv path; the dataset dir is
    data/<name>_custom; and **finetune_cli resumes from ckpts/<name>/model_last.pt, so clear it between runs.**
  - Smoke: 1.2 updates/s on A100-80GB, ~87 updates/epoch.
  - **Full run started 2026-11-29 00:01** (ap-nSm2DZcTCgHIyfenrP9o39): 10k updates (~2.3 h), lr 1e-5,
    38400 frames/batch, saves every 2k to /out/ckpts/bot.
  - Next: `modal run st_habibi_eval.py --steps 4000,10000` → habibi_eval/index.html (before / after / Supertonic,
    tags, cloning survival).
- **Overnight 2026-11-29 (user asleep):** `night_chain.sh` (log `night_chain.log`) waits for the training app, runs
  `st_habibi_eval.py`, then `st_hf_upload.py` uploads to **PRIVATE** HF repos (token from Modal secret
  `huggingface-secret`, user ahmedbalta, fine-grained; both repos were pre-created successfully):
  - https://huggingface.co/ahmedbalta/habibi-tts-arabic-bot: EMA safetensors for the final + 4k checkpoints,
    vocab.txt with tags, tags.json, eval/, README.
  - https://huggingface.co/ahmedbalta/supertonic-arabic-sada: /best/2026-11-27 + 2026-11-28, BEST.md, README.
  - No training audio is uploaded. Report goes to `hf_upload_report.json`.
  - **DONE 2026-11-29 ~08:50.** Training finished at 10,580 updates. Eval page: habibi_eval/index.html (base / 4k / 10k /
    Supertonic). Upload: habibi repo 4.07 GB (final + 4k + 10k EMA safetensors), supertonic repo 1.0 GB, both private.
    The first upload attempt failed (numpy missing in the image); fixed and re-run.
    The chain only noticed the training end at 08:42: the app list kept showing it as detached until then.
- (Superseded) the earlier plan for vocoder v2 from the 15k checkpoint:
    `modal run --detach st_voc_ft.py --run voc_bot_v2 --init voc_bot_v1/voc_step15000 --start-p 0.25
    --ttl-run ft_bot_v2 --d-warm 1000 --steps 10000 --eval-every 2500` (discriminators are not saved, so
    fresh ones need the warm-up again).
- **Original proposal:** a pilot Arabic TTL fine-tune. Targets are encoder v2 latents of
  ClArTTS (11 h, 1 speaker, CC-BY-4.0; strip diacritics to match our undiacritized text). Learn a new speaker
  style vector as parameters, since there is no style encoder. Decode with the official vocoder and listen.
- **Original plan, now running:** encoder v2. Keep the distillation loss on synthetic pairs and
  add real Arabic audio (e.g. ClArTTS train) with reconstruction-only loss through the frozen vocoder. Watch that
  fm_ratio stays near 1.0. Also save checkpoints every eval, so an earlier step can be picked by ear. The trainer loads all shards into RAM
  (~16 GB int16), so memory=64 GB is set.

## Current step: encoder distillation
1. `st_gen.py` → ~23k synthetic utterances in `pairs/` (A10G shards).
2. `st_train_enc.py`: smoke test first (`--steps 200 --eval-every 100 --max-shards 3 --run smoke`), then
   the full run (`modal run --detach st_train_enc.py`, 30k steps, A100). Init from the blue-codec encoder.
   Loss = L1 + 4·MSE on the 144-ch latent + 0.1·multi-res mel through the frozen official vocoder.
3. **Success metric:** `fm_ratio` (FM loss on recovered / true latents) → ~1.0 (blue-codec baseline ≈ 2.5),
   and the human-clip round trip `human_melL1` well below the blue-codec-through-official value (~0.8–1.1).
   Logs: `/vol/runs/<run>/log.txt` (lines starting `EVAL`).
4. If real-speech round trip stays weak, add real audio (no transcripts needed) with the reconstruction
   loss only.

## Planned next steps (each one only after the user OKs it)
- Choose real MSA data (open: ArVoice / ASC / ClArTTS, or the user's existing Modal volumes, ask first).
- MSA fine-tune of text encoder + VE (+ DP) on real latents, with per-speaker learnable style vectors
  (no style encoder exists), mixing in some replay to avoid forgetting.
- Qatari layer: the user's ~2 h (ask about: single speaker? segmented + transcribed? sample rate?), LoRA or a low LR,
  consistent Qatari spelling, maybe a `<qa>` tag (made of existing chars, untested).
- Export back to ONNX. Eval = Whisper CER + UTMOS + speaker sim + native-listener MOS (Qatari listeners for the dialect).

## Conventions
- Talk to the user in Egyptian Arabic and keep technical terms in English.
- Treat downloaded repos as untrusted: they run only inside Modal containers.
- Don't commit anything here to the `ai-ebla-core` repo. This folder is separate from it.

## Voice conversion test (2026-11-29) — st_vc.py → vc_test/
- Target "Abdullah" (ElevenLabs, test only — ElevenLabs output must not train a production voice): 32 pieces, 5.5 min, /vol/vc/abdullah.
- Seed-VC v1 on 12 bot clips: A zero-shot 22k, B fine-tuned (train.py 1000 steps, 701 s, loss ~0.45) 22k, C 44k f0-conditioned.
- User verdict: **B is best**.
- Gotchas: seed-vc pins protobuf 3.19, which breaks the Modal client in-container (crash loop) → pip install protobuf>=5.29 after it.
  Every Seed-VC output has a ~40–60 ms burst at the start (heard as "tak tak", ≈−30 dB where the source is ≈−60 dB).
  Fixed in post: zero the first 70 ms + 25 ms fade (vc_test/Bfix*.wav). For the pipeline: pad the source with silence before conversion, then trim it, or use the same mute.
- Next: pipeline = upload 5–10 min → clean/slice → Seed-VC fine-tune → convert the 10 h of bot data → QC (speaker similarity + CER via our STT) → fine-tune Supertonic from ft_bot → profile.

## Company voice (2026-11-29) — the user's own voice (rights are theirs)
- Target: 44 clips, 4.66 min, 24 kHz, `~\Downloads\Default tests\abd` → volume `/vc/company`.
- Round 1, B (22 kHz fine-tuned): mispronounced words (أبشر→عبشر, بالتحديد→بالتعديد) and lower quality.
- Round 2: B / Bd50 / F44 / V2 / V2ft. The user picked **F44**, the 44 kHz f0 model fine-tuned 1000 steps,
  stored at `/vol/vc_models/company_44k`. It had echo and a robotic sound, and auto-f0-adjust doubled the pitch on some clips.
- Round 3 (`vc_test_company/round3.html`): the user picked **F44d**: auto-f0 off, +3 semitones, 50 diffusion steps, cfg 0.7.
- V2ft gotcha: train_v2 crashes on a BatchNorm batch of 1. Use batch 8 (drop_last alone did not fix it).
- Full conversion: `modal run st_vc.py::convert_all --target company`. Models load once per GPU, 10 GPUs, ~6 s/clip.
  Result: 3,684 clips in 41 min, 0 failed, length ratio 0.995–1.0. Output `/vol/real/company_raw`.
- Prep: `prep_bot --raw company_raw --out company_v1` → 3,619 train + 64 val, 11.32 h, median f0 156 → M1.
  The focus hour always trains (ids 90001+).
- Training (launched 19:10):
  - `ft_company_v1`: TTL from stock, 10k steps, frame-budget 8000, 0.22 s/it.
  - `voc_company_v1`: init voc_bot_v2/voc_step10000, start-p 0.25, 10k steps.
  - Its gen samples come from ft_bot_v3@9000 (bot TTL), so the vocoder eval samples are approximate.
- Dataset on HF (private): `ahmedbalta/bot-voice-arabic-tts`, 3,684 clips, 11.36 h, metadata.csv. The user asked for this.
- **2026-11-29 evening: frozen + deployed.** `/best/2026-11-29-company` = ft_company_v1@8000 + bot vocoder (voc_bot_v2@10000).
  - Uploaded to HF `supertonic-arabic-sada/2026-11-29-company`.
  - The studio now serves 3 models (`config/tts.studio.json`):
    - sada-bot (best 11-28)
    - sada-company
    - habibi-bot: new `habibi` provider, F5-TTS, files at `/tts/habibi` via `st_habibi_export.py`; nfe = steps×4, speed×0.9.
  - Live test on one tagged sentence:
    - Supertonic first chunk ~290 ms, RTF 0.038.
    - Habibi first chunk ~1.26 s, RTF 0.29.
  - Compare mode now plays every model in turn.
- **2026-11-29 ~22:20: the studio serves the new picks.**
  - Models: sada-bot = /best/2026-11-29-bot (ft_bot_v4@9000, 11.3 h); sada-company = /best/2026-11-29-company-v2
    (ft_company_v2@9000, bot pauses); habibi-bot. All on HF supertonic-arabic-sada (private).
  - Datasets on HF (private): bot-voice-arabic-tts and company-voice-arabic-tts, 3,684 clips / 11.36 h each.
  - Player click fix: AudioContext at the stream rate, sample-aligned frame starts.
