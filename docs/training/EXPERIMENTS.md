# Experiments

Every training run and test, in order, with the result and the decision. The full narrative is in [LOG.md](LOG.md).
**Add a row for every new run.**

Verdicts by ear are the user's. ✅ = adopted, ❌ = rejected, ➖ = informative only.

## 2026-11-24 · Baseline and setup

| # | Experiment | Result | Decision |
|---|---|---|---|
| 1 | Stock Supertonic 3 on MSA (Whisper CER) | CER 0–0.8% undiacritized; diacritized slightly worse and ~20% slower | ➖ Train on undiacritized text |
| 2 | Numbers in raw text | Broken ("2024"→"2020") | ✅ Spell numbers out in code (`speech_service/tts/numbers.py`), not in the model |
| 3 | PyTorch port (yentur) vs ONNX | Exact (corr 1.000000) | ✅ Training base |
| 4 | masab009 port | VE cross-attention not ported | ❌ |
| 5 | blue-codec encoder as the audio→latent encoder | Wrong latent space (FM 0.25 vs 0.10) | ❌ Distill our own |
| 6 | CPU streaming benchmark | 3-word first chunk at 8 steps: TTFA 0.74 s; RTF 0.26 | ➖ Growing chunks |

## 2026-11-24 → 26 · Audio→latent encoder

| # | Experiment | Result | Decision |
|---|---|---|---|
| 7 | Synthetic pairs | 23,000 utterances, 40 h, 31 languages (~1/3 Arabic) | ➖ |
| 8 | Encoder v1 (distill on synthetic) | fm_ratio 1.007 (great), but by ear worse than blue-codec on real audio | ❌ |
| 9 | Encoder v2 (+ real-audio reconstruction loss) | fm_ratio 1.42; real mel L1 0.97→0.56 | ✅ Used for all training data |
| 10 | Oracle latent test | The vocoder ceiling is the main loss on the bot voice | ➖ → fine-tune the vocoder |
| 11 | Blue decoder instead of the official vocoder | Noise/buzz on generated speech | ❌ Keep the official vocoder |

## 2026-11-26 → 28 · Supertonic fine-tunes

| # | Run | Data | Result | Decision |
|---|---|---|---|---|
| 12 | `ft_pilot_clartts` | ClArTTS 11 h | Learns Arabic, but classical i'rab and noisy data → noisier | ❌ |
| 13 | `ft_bot_v1` | Bot 4.5 h | Tags and emotions work; robotic and fast. Two bugs found: O(L²) rel-pos loop (25 s/it) and batched padding (durations 39% off) | ➖ Both fixed in `st_common` |
| 14 | `ft_bot_v2` | Bot 4.5 h | dur_ratio 0.96–1.04 | ✅ Part of best 11-27 |
| 15 | `voc_bot_v1` | Bot | Held-out mel L1 0.71→0.41 | ✅ Part of best 11-27 |
| 16 | Style-inversion cloning | — | Bad by ear | ❌ |
| 17 | `ft_bot_v3` + `voc_bot_v2` (start-p 0.25 onset fix) | Bot 10.4 h | val_fm 0.1017; vocoder 0.392 | ✅ best 11-28 |
| 18 | Preset voices on the fine-tune | Drift toward the bot voice on long text | ➖ Presets removed from the studio |

## 2026-11-28 → 29 · Habibi (F5-TTS)

| # | Experiment | Result | Decision |
|---|---|---|---|
| 19 | Habibi MSA vs Supertonic | Better cloning; faster speech; lower quality | ➖ Speed 0.9 picked |
| 20 | Habibi fine-tune on the bot data with tags (10,580 updates) | "Close but not the best" | ✅ Served as a third model |
| 21 | OmniVoice | Weights CC-BY-NC | ❌ License |

## 2026-11-29 · Focus hour (numbers, EBLA, real estate)

| # | Experiment | Result | Decision |
|---|---|---|---|
| 22 | 438 hand-written sentences: 216 numbers (heavy on 9/10), 71 EBLA, 90 real estate / التملك, 61 places | Collected from the bot in ~2.5 h with 0 failures; 11.36 h total | ✅ On HF `bot-voice-arabic-tts` |
| 23 | `ft_bot_v4` | Bot 11.32 h (with the focus hour): val_fm 0.1008 @9k | ✅ **best 11-29-bot (served)** |

## 2026-11-29 · Voice conversion → company voice

| # | Experiment | Result | Decision |
|---|---|---|---|
| 24 | Seed-VC on "Abdullah" (ElevenLabs test voice): A zero-shot / B fine-tuned / C 44k | B best; ~50 ms "tak" burst at each onset | ➖ Burst muted in code. ElevenLabs output must not train production |
| 25 | Company voice, round 1 (B, 22 kHz) | Mispronunciations (أبشر→عبشر), lower quality | ❌ |
| 26 | Round 2: Bd50 / F44 / V2 / V2ft | F44 (44 kHz fine-tuned) closest, but echo/robotic | ➖ |
| 27 | Round 3: F44a–d, F44L | **F44d** (pitch adjust off, +3 st, 50 steps, cfg 0.7) | ✅ Conversion setting |
| 28 | `convert_all` | 3,684 clips in 41 min on 10 GPUs; length ratio 0.995–1.0 | ✅ |
| 29 | `ft_company_v1` + `voc_company_v1` | New vocoder learned the VC echo; the bot vocoder is cleaner | ✅ TTL + bot vocoder → best 11-29-company (v1) |
| 30 | Pause filter at inference (de-click + room tone) | Worse; audible noise | ❌ Removed |
| 31 | Room tone added to the data | Stopped before training (same noise risk) | ❌ |
| 32 | Fill Seed-VC's dead pauses with the bot clip's own pauses → `ft_company_v2` | Pauses at −59 dB like the bot; val_fm 0.078 | ✅ **best 11-29-company-v2 (served)** |
| 33 | "tak tak" heard in every model | The browser resampled every 0.2 s frame separately | ✅ Fixed in the UI player |

## Next candidates

- Longer and cleaner company recordings (10+ min, 44.1/48 kHz) → re-run Pipeline C.
- Filter the converted clips by quality (speaker similarity + CER via our STT) before training.
- Init the company TTL from the bot model instead of stock, to keep emotions cleaner.
- Habibi on the 11.3 h set.
- Turn Pipeline C into a product: upload → automatic voice profile.
