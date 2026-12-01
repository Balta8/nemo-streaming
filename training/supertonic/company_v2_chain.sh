#!/usr/bin/env bash
# bot pauses -> prep company_v2 -> TTL ft_company_v2 (vocoder stays the bot's)
set -u
cd "$(dirname "$0")"   # training/supertonic
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1 COLUMNS=200
log() { echo "[$(date +%H:%M)] $*"; }
log "bot pauses"
modal run st_vc.py::bot_pauses > company_bp.log 2>&1; log "$(grep BOT_PAUSES_DONE company_bp.log)"
grep -q BOT_PAUSES_DONE company_bp.log || { log "BOT PAUSES FAILED"; exit 1; }
modal run st_ft.py::prep_bot --raw company_raw_bp --out company_v2 > company_prep2.log 2>&1
log "$(grep -E 'saved' company_prep2.log)"
NVAL=$(grep -o "use --n-val [0-9]*" company_prep2.log | grep -o "[0-9]*$")
[ -n "$NVAL" ] || { log "PREP FAILED"; exit 1; }
modal run st_ft.py::train --data company_v2 --run ft_company_v2 --init-voice M1 --n-val "$NVAL" \
    --steps 10000 --eval-every 1000 --frame-budget 8000 > company_ttl2.log 2>&1
log "TTL: $(grep EVAL company_ttl2.log | tail -1)"
log "chain finished"
