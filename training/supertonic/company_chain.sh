#!/usr/bin/env bash
# 2026-11-29: bot data -> company voice (Seed-VC F44d) -> prep -> TTL + vocoder fine-tunes (detached on Modal)
set -u
cd "$(dirname "$0")"   # training/supertonic
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1 COLUMNS=200
log() { echo "[$(date +%H:%M)] $*"; }
log "convert all bot clips (10 GPUs)"
modal run st_vc.py::convert_all --target company --workers 10 > company_convert.log 2>&1
log "$(grep CONVERT_DONE company_convert.log | tail -1)"
grep -q CONVERT_DONE company_convert.log || { log "CONVERT FAILED"; exit 1; }
log "prep company_v1"
modal run st_ft.py::prep_bot --raw company_raw --out company_v1 > company_prep.log 2>&1
log "$(grep -E 'saved|median f0|Error' company_prep.log | tail -3 | tr '\n' ' ')"
grep -q "saved" company_prep.log || { log "PREP FAILED"; exit 1; }
NVAL=$(grep -o "use --n-val [0-9]*" company_prep.log | grep -o "[0-9]*$")
log "launch TTL ft_company_v1 (n_val $NVAL) and vocoder voc_company_v1"
modal run --detach st_ft.py::train --data company_v1 --run ft_company_v1 --init-voice M1 --n-val "$NVAL" \
    --steps 10000 --eval-every 1000 --frame-budget 8000 > company_ttl.log 2>&1 &
sleep 60
modal run --detach st_voc_ft.py --run voc_company_v1 --init voc_bot_v2/voc_step10000 --start-p 0.25 \
    --data company_v1 --n-val "$NVAL" --ttl-run ft_bot_v3 --ttl-step 9000 --steps 10000 --eval-every 2500 > company_voc.log 2>&1 &
sleep 240
log "TTL: $(grep -E 'train [0-9]+ clips|step|Error' company_ttl.log | tail -2 | tr '\n' ' ')"
log "VOC: $(grep -E 'step|Error' company_voc.log | tail -2 | tr '\n' ' ')"
log "chain launched both trainings"
