#!/usr/bin/env bash
# Overnight chain (2026-11-29): wait for the Habibi fine-tune -> evaluate -> upload to Hugging Face (private repos).
set -u
cd "$(dirname "$0")"   # training/supertonic
export PYTHONIOENCODING=utf-8 COLUMNS=200 MSYS_NO_PATHCONV=1
APP=ap-nSm2DZcTCgHIyfenrP9o39
log() { echo "[$(date +%H:%M)] $*"; }

log "waiting for training app $APP"
while modal app list 2>/dev/null | grep "$APP" | grep -q "detached\|running"; do sleep 120; done
log "training app ended"
modal volume ls habibi-bot-ft /ckpts/bot 2>&1 | grep -o "model_[a-z0-9]*\.pt" | sort | tr '\n' ' '; echo

STEPS=$(modal volume ls habibi-bot-ft /ckpts/bot 2>/dev/null | grep -o "model_[0-9]*\.pt" | grep -o "[0-9]*" | sort -n | awk 'NR==1||1' | tr '\n' ' ')
log "checkpoints: $STEPS"
EVAL="4000,10000"
echo "$STEPS" | grep -qw 10000 || EVAL="4000,last"
echo "$STEPS" | grep -qw 4000 || EVAL="last"

log "eval with steps $EVAL"
modal run st_habibi_eval.py --steps "$EVAL" > night_eval.log 2>&1
log "eval exit $? ; $(grep -- '->' night_eval.log | tail -1)"

log "upload"
modal run st_hf_upload.py --steps "${EVAL/last/}" > night_upload.log 2>&1
log "upload exit $? ; $(grep 'uploaded:' night_upload.log | tail -1 | head -c 600)"
grep -i "Traceback\|Error" night_eval.log night_upload.log | head -5
log "chain finished"
