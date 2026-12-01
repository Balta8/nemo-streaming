#!/usr/bin/env bash
# 2026-11-29: finish the focus-hour collection (switching to the 2nd Telegram account if the 1st stops or stalls)
# -> merge into production-merged -> Modal volume -> private HF dataset.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${TTS_DATA_DIR:?set TTS_DATA_DIR to the bot data folder (production-focus, production-merged, focus-1h.jsonl)}"
cd "$TTS_DATA_DIR"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MSYS_NO_PATHCONV=1
log() { echo "[$(date +%H:%M)] $*"; }
ACC2="${TELEGRAM_SESSION_2:-production-10h/instinct-account2.session}"   # the 2nd account's session file (never commit it)
STALL=480   # seconds without a new recording -> treat the account as done for today

saved() { ls production-focus/audio/*.wav 2>/dev/null | grep -vc partial; }
kill_collector() {
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*collect_telegram.py*production-focus*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
}
wait_collector() {   # $1 = log file; returns 0 = all done, 1 = stopped/stalled
  local f=$1
  while true; do
    grep -qE "^438/438 " "$f" 2>/dev/null && return 0
    if grep -q "Stopped" "$f" 2>/dev/null; then log "collector stopped: $(grep Stopped "$f" | tail -1)"; return 1; fi
    local age=$(( $(date +%s) - $(stat -c %Y "$f") ))
    if [ "$age" -gt "$STALL" ]; then log "no new recording for ${age}s at $(saved)/438"; kill_collector; return 1; fi
    sleep 30
  done
}

log "account 1: waiting ($(saved)/438 saved)"
if ! wait_collector collect-focus.log; then
  sleep 10
  log "switching to account 2 at $(saved)/438"
  [ -f production-focus/instinct-account1.session ] || mv production-focus/instinct.session production-focus/instinct-account1.session
  cp "$ACC2" production-focus/instinct.session
  rm -f production-focus/.telegram-pending.json production-focus/.telegram-pending.tmp   # an unanswered account-1 request is re-sent
  set -a; . ./.env; set +a
  uv run --python 3.13 --with telethon --with imageio-ffmpeg --with qrcode python collect_telegram.py \
      --input focus-1h.jsonl --output production-focus --timeout 600 < /dev/null > collect-focus-2.log 2>&1 &
  if ! wait_collector collect-focus-2.log; then
    log "BOTH ACCOUNTS STOPPED at $(saved)/438 — merging and uploading what we have"
  fi
fi
log "collection finished: $(saved)/438 wavs"

uv run --python 3.13 python merge_focus.py || { log "MERGE FAILED"; exit 1; }
powershell -NoProfile -ExecutionPolicy Bypass -File "$HERE/../supertonic/upload_bot.ps1" || { log "MODAL AUDIO UPLOAD FAILED"; exit 1; }
modal volume put supertonic-ar focus-1h.jsonl /real/focus-1h.jsonl --force || { log "MODAL TEXT UPLOAD FAILED"; exit 1; }
log "on Modal"

cd "$HERE/../supertonic"
modal run st_hf_dataset.py > hf_dataset.log 2>&1 || { log "HF UPLOAD FAILED"; tail -5 hf_dataset.log; exit 1; }
log "HF: $(grep HF_DATASET hf_dataset.log | tail -1)"
log "chain finished"
