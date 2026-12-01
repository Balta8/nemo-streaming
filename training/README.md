# Training: how the Speech Studio voices are made

This folder holds everything behind the TTS models that `speech_service` serves:
- the data-generation code,
- the Supertonic 3 Arabic fine-tunes (bot voice, company voice),
- voice conversion for new voices,
- Habibi (F5-TTS),
- evaluation pages,
- uploads.

| Where | What |
|---|---|
| [`data_gen/`](data_gen) | Write training sentences (LLM or by hand), collect the bot's audio from Telegram, merge |
| [`supertonic/`](supertonic) | All Modal jobs: encoder, TTL and vocoder fine-tunes, voice conversion, Habibi, eval pages, HF uploads |
| [`../docs/training/EXPERIMENTS.md`](../docs/training/EXPERIMENTS.md) | Every experiment we ran, its result and the decision taken |
| [`../docs/training/BEST.md`](../docs/training/BEST.md) | The frozen best models, file by file |
| [`../docs/training/LOG.md`](../docs/training/LOG.md) | The full day-by-day log (long; the "CURRENT STATE" section at the top is the summary) |

**Rule:** every new run or experiment gets a line in `EXPERIMENTS.md`, and every new best gets a dated
folder and a section in `BEST.md`. Never overwrite a `/best/<date>` folder.

---

## 1. Setup

| Need | How |
|---|---|
| Compute | **Modal** only (workspace `ahmedbalta10`, up to 10 GPUs at once). Nothing trains locally. |
| Modal CLI | `uv tool install modal`, then `modal setup`. In PowerShell, set `$env:PYTHONIOENCODING="utf-8"` (Arabic output). In Git Bash, set `MSYS_NO_PATHCONV=1` (otherwise `/paths` get mangled). |
| Local Python | Use `uv run --python 3.13 ...`; there is no system Python. |
| Secrets | Modal secret `huggingface-secret` (HF token). `data_gen/.env` holds `OPENAI_API_KEY`, `TELEGRAM_API_ID` and `TELEGRAM_API_HASH`. **Never commit `.env` or `*.session`.** |
| Data folder | Audio is not in git. Set `TTS_DATA_DIR` to the bot data folder (the one with `production-merged/audio`, `batch-10h.jsonl`, `focus-1h.jsonl`). |

**Modal volume `supertonic-ar`** (mounted at `/vol` in the training jobs and at `/tts` in Speech Studio):

| Path | Contents |
|---|---|
| `repos/`, `hf/` | Supertonic code (yentur PyTorch port, official helper) and stock weights |
| `real/bot_raw/` | Bot clips, 48 kHz (3,684 = the 10 h set + the 438-clip focus hour) |
| `real/batch-10h.jsonl`, `real/focus-1h.jsonl` | Text of every clip (`train_text` with tags, `teacher_text`, emotion, events) |
| `real/company_raw/`, `real/company_raw_bp/` | The bot clips in the company voice: raw voice conversion, and with the bot's pauses filled in |
| `ft/*.pt` | Training sets: encoder-v2 latents + text. Current: `bot_v3`, `company_v2`. `bot_v2` is the older 10 h set |
| `runs/<run>/` | Training outputs (`ttl_step{N}.safetensors`, `voice_style_step{N}.json`, `log.txt`, samples) |
| `best/<date>/` | Frozen models served by the studio (`ttl`, `voice_style`, `vocoder`, `encoder`) |
| `vc/<name>/`, `vc_models/<name>/` | Target-voice recordings and fine-tuned Seed-VC models |
| `habibi/` | Habibi model, vocab, tags, reference clip, as served by the studio |

Hugging Face (all **private**):
- Models: `ahmedbalta/supertonic-arabic-sada` (one folder per frozen date) and `ahmedbalta/habibi-tts-arabic-bot`.
- Datasets: `ahmedbalta/bot-voice-arabic-tts` and `ahmedbalta/company-voice-arabic-tts`.

---

## 2. Pipeline A: training data for the bot voice

The "teacher" is the Instinct Telegram bot. We write the text, the bot speaks it, and we keep the pairs.

1. **Write sentences.** Pick one of:
   - LLM: `python data_gen/generate.py --repeats N --output batch.jsonl`. This makes a balanced grid of scenario ×
     MSA/Qatari/mixed × English × emotion. It validates dialect, length and digits, and adds event tags.
   - Focus set: `python data_gen/generate_focus.py --output focus.jsonl`. This targets numbers, EBLA, real
     estate and places. Numbers are spelled out by `speech_service/tts/numbers.py`, the same code the
     studio runs.
   - **By hand** (no API credit needed): write JSONL lines `{"f": focus, "v": msa|qatari|mixed, "e": emotion, "s": [sentences with digits]}`
     in `data_gen/focus-hand/`. Then run `python data_gen/generate_focus.py --from data_gen/focus-hand/*.jsonl --output focus-1h.jsonl`.
     Every check still runs.
   - Review page: `<output>.review.html` shows display text / training text / what the bot receives.
   - Pronunciation hints (diacritics sent to the bot only) live in `lexicon.txt` and `lexicon-focus.txt`.
2. **Collect audio from the bot:**
   `python data_gen/collect_telegram.py --input focus-1h.jsonl --output <TTS_DATA_DIR>/production-focus`.
   - Load `.env` into the environment first.
   - It needs a signed-in `instinct.session` in the output folder.
   - It is resumable, with about 20 s per clip.
   - The bot may stop answering an account after a while. `data_gen/focus_chain.sh` watches for that and
     switches to the 2nd account's session.
3. **Merge and upload:**
   - `python data_gen/merge_focus.py` puts everything into `production-merged`.
   - `powershell -File supertonic/upload_bot.ps1` sends the new clips to `/real/bot_raw`. It is incremental.
   - `modal volume put supertonic-ar focus-1h.jsonl /real/focus-1h.jsonl` uploads the text.
4. **Publish the dataset:** `modal run supertonic/st_hf_dataset.py` uploads to the private HF dataset with `metadata.csv`.

---

## 3. Pipeline B: train the Supertonic bot voice

Run everything from `training/supertonic/`.

1. **Prepare.** `modal run st_ft.py::prep_bot --raw bot_raw --out bot_v3`
   - Encodes every clip with encoder v2 into `/ft/bot_v3.pt`.
   - Prints `--n-val` and the suggested `--init-voice` (from the median pitch).
   - **Always pass `--out` with a new name.** The default overwrites `bot_v2.pt`.
   - The focus hour (ids `90001`+) always goes to training. Validation comes from the 10 h set.
2. **Train the TTL** (text encoder + vector estimator + duration predictor + a learned voice style):
   `modal run --detach st_ft.py::train --data bot_v3 --run ft_bot_v4 --init-voice M1 --n-val 64 --steps 10000 --eval-every 1000 --frame-budget 8000`
   - It runs from stock weights.
   - Speed: about 0.23 s/it on an A100, about 45 min for 10k steps.
   - It saves `ttl_step{N}` and `voice_style_step{N}` at every eval.
   - Pick the step by `val_fm` / `dur_err` in `log.txt`, then **by ear**.
3. **Vocoder (optional):**
   `modal run --detach st_voc_ft.py --run voc_X --init voc_bot_v2/voc_step10000 --start-p 0.25 --data bot_v3 --ttl-run ft_bot_v4 --ttl-step 9000 --steps 10000 --eval-every 2500`
   - This is a GAN fine-tune of the official vocoder on real audio.
   - The current bot vocoder (`voc_bot_v2`) is good. Retrain it only for a new real-audio voice.
4. **Listen.**
   - `modal run st_vs.py::multi --spec "key|label|ttl|style|vocoder;..." --out compare_X` builds one page with N
     models on the same sentences. It includes the focus sentences (numbers, EBLA, التملك, «أبشر… بالتحديد»).
   - `st_vs.py::main` gives a best-vs-new page. It also includes real held-out clips through both vocoders.
5. **Freeze:**
   - `modal volume cp` the chosen `ttl_step`, `voice_style_step`, vocoder and encoder into `/best/<date>-<name>/`.
   - Add a section to `BEST.md`.
   - Run `modal run st_hf_upload.py::best --day <date>-<name>`.
6. **Serve:**
   - Point `config/tts.studio.json` at the new `/best` folder.
   - Run `modal deploy deploy/modal_app.py`.
   - Stop old containers with `modal container stop -y <id>`.

---

## 4. Pipeline C: a new voice from ~5 minutes of audio (voice conversion)

We proved this once on the company voice. The idea: turn the whole bot dataset into the new voice. Words, timing,
emotions and tags stay the bot's. Then train Supertonic on it exactly like Pipeline B.

1. **Target audio:**
   - 5 minutes or more of one speaker, clean, no music.
   - 44.1/48 kHz is better than 24 kHz.
   - No transcript needed.
   - Upload with `modal volume put supertonic-ar <folder> /vc/<name>`.
2. **Pick the conversion settings by ear:**
   - Run `modal run st_vc.py::round2 --target <name> --kinds F44,V2,V2ft --page round2`.
   - Then try `F44a..F44d,F44L --page round3`.
   - Each variant converts the same 12 bot clips: neutral, laugh, crying, whisper, sigh, cough, angry.
   - The company voice won with **F44d**: the 44 kHz f0 model fine-tuned on the target, pitch auto-adjust off,
     +3 semitones, 50 steps, cfg 0.7.
   - The fine-tuned VC model is kept in `/vc_models/<name>_44k`.
3. **Convert everything:** `modal run st_vc.py::convert_all --target <name>`.
   - 10 GPUs, models loaded once per GPU, about 41 min for 3,684 clips.
   - The onset burst Seed-VC adds is removed.
4. **Fill the pauses:** `modal run st_vc.py::bot_pauses --dst <name>_raw_bp`.
   - Seed-VC leaves the pauses dead silent (exact zeros).
   - A model trained on that leaves ticks in its pauses.
   - This step copies the original bot clip's own pauses into the converted clip (same timing).
5. **Prep and train:**
   - `prep_bot --raw <name>_raw_bp --out <name>_v1`, then `train` as in Pipeline B.
   - **Keep the bot vocoder.** A vocoder trained on converted audio learns Seed-VC's echo.
6. Listen, freeze and serve as in Pipeline B.

Known limits:
- Some echo on emotional events (laugh, crying, whisper). It is inherited from the conversion.
- The next lever is longer and cleaner target audio.

---

## 5. Pipeline D: Habibi (F5-TTS)

- `modal run st_habibi_ft.py::prep`, then `train`:
  - Fine-tunes Habibi **Specialized/MSA** (Apache-2.0) on the bot data.
  - Tags become private-use characters (U+E000…) added to the vocab.
  - Arabic punctuation maps to Latin (the vocab has no ، ؛ ؟).
- `st_habibi_eval.py` builds a before/after page.
- `st_habibi_export.py` copies the model, vocab, tags and reference clip to `/habibi` for the studio.
- Served by `speech_service/engines/habibi.py`: speed ×0.9 (the user's pick), nfe = steps × 4.

---

## 6. Script index (`supertonic/`)

| Script | Purpose |
|---|---|
| `st_common.py` | Shared `ST3` (exact PyTorch Supertonic 3) and losses. Patches: vectorized rel-pos (about 1000× faster), padding fix for batched text (`text_lengths`) |
| `st_setup.py`, `st_baseline.py`, `st_parity.py`, `st_codec.py` | Setup, ONNX baseline (CER), PyTorch↔ONNX parity, blue-codec check |
| `st_gen.py`, `st_train_enc.py`, `st_real.py` | Synthetic pairs, audio→latent encoder distillation (v1, v2 with real audio), real-audio sets |
| `st_roundtrip.py`, `st_oracle.py`, `st_listen.py`, `st_bench*.py`, `st_cmp_dec.py`, `st_dec_tts.py` | Encoder and decoder diagnostics and benchmarks |
| `st_ft.py` | `prep`, `prep_bot`, `train` (TTL fine-tune), `profile`, `padcheck` |
| `st_voc_ft.py` | Vocoder GAN fine-tune |
| `st_diag_ft.py`, `st_listen_ft.py`, `st_compare.py`, `st_final.py`, `st_vs.py` | Evaluation and listening pages |
| `st_clone.py`, `st_presets.py` | Style-inversion cloning test (rejected), preset-voice drift test |
| `st_vc.py` | Voice conversion: tests (`run`, `round2`), `convert_all`, `bot_pauses`, `room_tone` (rejected) |
| `st_habibi*.py`, `st_f5_inspect.py`, `habibi_page.py` | Habibi tests, fine-tune, eval, export |
| `st_hf_upload.py`, `st_hf_dataset.py` | Private HF uploads (models, `best` folders, datasets) |
| `*_chain.sh` | The exact chains we ran (prep → train, convert → prep → train). Copy one for a new run |

## 7. Gotchas

- **Judge by ear.** The metrics (mel L1, fm_ratio) disagreed with the user's ear more than once. Every run ends
  in a listening page.
- **Modal:**
  - Importing one Modal script from another fails in the container. Inline the code, or use `add_local_python_source`.
  - Local entrypoints run on your machine, so don't import numpy there.
  - After a redeploy an old warm container can keep serving. Stop it.
- **Seed-VC:**
  - It pins protobuf 3.19, which breaks the Modal client (crash loop). The image upgrades protobuf afterwards.
  - V2 training needs batch ≥ 8 (a BatchNorm batch of 1 crashes).
- **Browser playback** must run the AudioContext at the stream's sample rate. Otherwise every 0.2 s frame
  clicks. This is fixed in the UI.
