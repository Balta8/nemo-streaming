# Upload NEW finished bot clips (and the text set) to the Modal volume, incrementally.
# Tracks what was already sent in bot_uploaded.txt next to this script, so re-running only sends new clips.
# Usage:  powershell -ExecutionPolicy Bypass -File upload_bot.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:TTS_DATA_DIR) { throw "Set TTS_DATA_DIR to the bot data folder (the one with production-merged\audio)." }
$src = Join-Path $env:TTS_DATA_DIR "production-merged\audio"
$jsonl = Join-Path $env:TTS_DATA_DIR "batch-10h.jsonl"
$track = Join-Path $here "bot_uploaded.txt"
$stage = Join-Path $env:TEMP "bot_upload_stage"

$done = @{}
if (Test-Path $track) { Get-Content $track | ForEach-Object { $done[$_] = $true } }

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
$new = Get-ChildItem $src -Filter *.wav | Where-Object { $_.Name -notmatch "partial" -and -not $done.ContainsKey($_.Name) }
Write-Host "$($new.Count) new clips to upload ($([math]::Round(($new | Measure-Object Length -Sum).Sum / 1MB)) MB)"
if ($new.Count -gt 0) {
    $new | Copy-Item -Destination $stage
    modal volume put supertonic-ar $stage /real/bot_raw --force
    if ($LASTEXITCODE -ne 0) { throw "modal volume put failed" }
    $new | ForEach-Object { $_.Name } | Add-Content $track
}
modal volume put supertonic-ar $jsonl /real/batch-10h.jsonl --force
if ($LASTEXITCODE -ne 0) { throw "text set upload failed" }
Remove-Item -Recurse -Force $stage
Write-Host "Done. Total uploaded: $((Get-Content $track -ErrorAction SilentlyContinue | Measure-Object).Count)"
