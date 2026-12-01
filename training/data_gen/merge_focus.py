"""Merge the focus hour (production-focus) into production-merged: copy WAVs, append manifest rows.

Idempotent: clips already in production-merged are skipped. batch_row is "focus:<row>" (row in focus-1h.jsonl),
so focus rows never collide with batch-10h row numbers.   Run:  python merge_focus.py
"""
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
SRC, DST = ROOT / "production-focus", ROOT / "production-merged"

order = {json.loads(l)["id"]: n for n, l in enumerate((ROOT / "focus-1h.jsonl").read_text(encoding="utf-8").splitlines(), 1) if l.strip()}
with (SRC / "dataset.csv").open(encoding="utf-8-sig", newline="") as f:
    new = list(csv.DictReader(f))
with (DST / "dataset.csv").open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields, have = reader.fieldnames, {r["audio_path"] for r in reader}
added = 0
with (DST / "dataset.csv").open("a", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
    for r in new:
        if r["audio_path"] in have:
            continue
        src, dst = SRC / r["audio_path"], DST / r["audio_path"]
        if not dst.exists():
            shutil.copy2(src, dst)
        cid = Path(r["audio_path"]).stem
        w.writerow({"text": r["text"], "audio_path": r["audio_path"], "batch_row": f"focus:{order[cid]}"})
        added += 1
print(f"merged {added} focus clips; production-merged now has {len(have) + added} rows")
