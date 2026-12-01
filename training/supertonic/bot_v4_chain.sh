#!/usr/bin/env bash
# bot data incl. the focus hour -> prep bot_v3 (NEW file; bot_v2.pt is kept) -> TTL ft_bot_v4 from stock
set -u
cd "$(dirname "$0")"   # training/supertonic
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1 COLUMNS=200
log() { echo "[$(date +%H:%M)] $*"; }
log "prep bot_v3"
modal run st_ft.py::prep_bot --raw bot_raw --out bot_v3 > bot_prep3.log 2>&1
log "$(grep -E 'saved' bot_prep3.log)"
NVAL=$(grep -o "use --n-val [0-9]*" bot_prep3.log | grep -o "[0-9]*$")
[ -n "$NVAL" ] || { log "PREP FAILED"; exit 1; }
modal run st_ft.py::train --data bot_v3 --run ft_bot_v4 --init-voice M1 --n-val "$NVAL" \
    --steps 10000 --eval-every 1000 --frame-budget 8000 > bot_ttl4.log 2>&1
log "TTL: $(grep EVAL bot_ttl4.log | tail -1)"
log "chain finished"
