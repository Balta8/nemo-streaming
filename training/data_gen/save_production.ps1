param(
    [Parameter(Mandatory)][ValidatePattern('^\d{5}(-[a-z]+)?$')][string]$Id,
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Ffmpeg,
    [Parameter(Mandatory)][int]$ExpectedSeconds
)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'production-10h'
$audio = Join-Path $root 'audio'
$manifest = Join-Path $root 'dataset.csv'
$relative = "audio/$Id.wav"
$destination = Join-Path $root $relative
$temporary = Join-Path $audio "$Id.partial.wav"
$pattern = '"id"\s*:\s*"' + [regex]::Escape($Id) + '"'
$matchesForId = @(Select-String -LiteralPath (Join-Path $PSScriptRoot 'batch-10h.jsonl') -Pattern $pattern)
if ($matchesForId.Count -ne 1) { throw "Expected exactly one batch row for $Id." }
$row = ConvertFrom-Json $matchesForId[0].Line

New-Item -ItemType Directory -Path $audio -Force | Out-Null
if ((Test-Path -LiteralPath $manifest) -and
    (Import-Csv -LiteralPath $manifest | Where-Object audio_path -eq $relative)) {
    throw "Recording $Id is already in the manifest."
}
if (Test-Path -LiteralPath $destination) { throw "Recording path already exists: $destination" }
& $Ffmpeg -hide_banner -loglevel error -n -i $Source -ac 1 -ar 48000 -c:a pcm_s16le $temporary
if ($LASTEXITCODE -ne 0) { throw 'WAV conversion failed.' }

# FFmpeg writes mono PCM16 at 48 kHz. The RIFF header adds under a millisecond here.
$seconds = (Get-Item -LiteralPath $temporary).Length / 96000.0
if ($seconds -lt ($ExpectedSeconds - 0.25) -or $seconds -ge ($ExpectedSeconds + 1.25)) {
    throw "Export duration $seconds does not match Telegram ($ExpectedSeconds seconds)."
}
Move-Item -LiteralPath $temporary -Destination $destination
[pscustomobject]@{ text = $row.teacher_text; audio_path = $relative } |
    Export-Csv -LiteralPath $manifest -Encoding utf8 -NoTypeInformation -Append
"Saved $relative ($([math]::Round($seconds, 2)) s)"
