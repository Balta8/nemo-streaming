"""Collect Instinct voice replies into the existing production WAV/CSV dataset."""

import argparse
import asyncio
import csv
from getpass import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import time
import wave


ROOT = Path(__file__).resolve().parent
BOT = "instinct_telegram_bot"
FIELDS = ("text", "audio_path")


def audio_path(row):
    return f"audio/{row['id']}.wav"


def verify_wav(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 48000):
            raise ValueError(f"Expected mono PCM16 WAV at 48 kHz: {path}")
        frames = audio.getnframes()
        if not frames or len(audio.readframes(frames)) != frames * 2:
            raise ValueError(f"Empty or truncated WAV: {path}")
        return frames / 48000


def read_queue(source, output):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = set()
    for row in rows:
        if not re.fullmatch(r"[0-9]{5}(?:-[a-z]+)?", row["id"]) or row["id"] in ids:
            raise ValueError(f"Invalid or duplicate ID: {row['id']}")
        if not row["teacher_text"].strip():
            raise ValueError(f"Empty request: {row['id']}")
        ids.add(row["id"])
    manifest = output / "dataset.csv"
    records = []
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("Unexpected CSV header.")
            records = list(reader)
    expected = {audio_path(row): row["teacher_text"] for row in rows}
    done = set()
    for entry in records:
        path = entry["audio_path"]
        if path in done or path not in expected or entry["text"] != expected[path]:
            raise ValueError(f"Unexpected or duplicate manifest entry: {path}")
        verify_wav(output / path)
        done.add(path)
    return rows, records, done


def replace_with_retry(source, destination):
    for attempt in range(8):
        try:
            source.replace(destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(min(0.25 * 2**attempt, 2))


def load_pending(path):
    temp = path.with_suffix(".tmp")
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if not temp.exists():
        return current
    candidate = json.loads(temp.read_text(encoding="utf-8"))
    identity = {"id", "text", "bot_id", "account_id", "before"}
    if not identity <= candidate.keys() or (
        current is not None and any(candidate.get(key) != value for key, value in current.items())
    ):
        raise ValueError("Pending journal and temporary update disagree; inspect them before resuming.")
    replace_with_retry(temp, path)
    return candidate


def save_pending(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    replace_with_retry(temp, path)


def commit(manifest, records, row):
    entry = {"text": row["teacher_text"], "audio_path": audio_path(row)}
    temp = manifest.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows([*records, entry])
    replace_with_retry(temp, manifest)
    records.append(entry)


def recover_staged_manifest(output, rows, records, done):
    manifest = output / "dataset.csv"
    staged = manifest.with_suffix(".tmp")
    if not staged.exists():
        return
    pending = load_pending(output / ".telegram-pending.json")
    row = next((row for row in rows if pending and row["id"] == pending["id"]
                and audio_path(row) not in done), None)
    if not pending or not pending.get("reply_id") or not row:
        raise ValueError("Staged CSV does not have a matching pending reply.")
    entry = {"text": row["teacher_text"], "audio_path": audio_path(row)}
    if pending["text"] != entry["text"]:
        raise ValueError("Pending text differs from the original request.")
    with staged.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS or list(reader) != [*records, entry]:
            raise ValueError("Staged CSV does not exactly extend the current manifest.")
    verify_wav(output / entry["audio_path"])
    replace_with_retry(staged, manifest)
    print(f"Recovered the saved WAV for {row['id']} into dataset.csv.", flush=True)


async def choose_audio_reply(client, candidates, sent_id, ffmpeg):
    if len(candidates) == 1:
        return candidates[0]
    reference = None
    for message in candidates:
        source = await client.download_media(message, file=bytes)
        if not source:
            raise ValueError(f"Could not compare audio reply {message.id}.")
        pcm = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"],
            input=source, stdout=subprocess.PIPE, check=True,
        ).stdout
        if not pcm or (reference is not None and pcm != reference):
            raise ValueError(f"Multiple different audio replies for message {sent_id}; check the chat.")
        reference = pcm
    print(f"Collapsed {len(candidates)} identical replies for message {sent_id}.", flush=True)
    return min(candidates, key=lambda message: message.id)


async def find_reply(client, bot, sent_id, timeout, ffmpeg):
    deadline = time.monotonic() + timeout
    while True:
        messages = await client.get_messages(bot, min_id=sent_id, limit=30)
        if any(message.out for message in messages):
            raise ValueError("Another outgoing message appeared. Keep the Instinct chat idle during collection.")
        audio = [
            message for message in messages
            if message.sender_id == bot.id and (message.voice or message.audio)
            and message.reply_to_msg_id in (None, sent_id)
        ]
        direct = [message for message in audio if message.reply_to_msg_id == sent_id]
        candidates = direct or audio
        if candidates:
            return await choose_audio_reply(client, candidates, sent_id, ffmpeg)
        if time.monotonic() >= deadline:
            raise ValueError(f"No audio for Telegram message {sent_id} yet. Restart to check the same message.")
        await asyncio.sleep(5)


async def sign_in(client, use_qr):
    if not use_qr:
        await client.start()
        return
    import qrcode
    from telethon.errors import SessionPasswordNeededError

    await client.connect()
    if await client.is_user_authorized():
        return
    print("On your phone: Telegram > Settings > Devices > Link Desktop Device.", flush=True)
    for _ in range(3):
        login = await client.qr_login()
        code = qrcode.QRCode(border=4)
        code.add_data(login.url)
        waiter = asyncio.create_task(login.wait())
        await asyncio.sleep(0)
        code.print_ascii(invert=True, tty=False)
        try:
            await waiter
        except asyncio.TimeoutError:
            print("QR expired. Scan the next code.", flush=True)
        except SessionPasswordNeededError:
            await client.sign_in(password=getpass("Telegram two-step verification password: "))
            return
        else:
            return
    raise ValueError("QR sign-in timed out. Restart when you are ready to scan.")


async def collect(args, rows, records, done):
    from imageio_ffmpeg import get_ffmpeg_exe
    from telethon import TelegramClient
    from telethon.errors import FloodWaitError

    api_id = os.environ.get("TELEGRAM_API_ID")
    api_hash = os.environ.get("TELEGRAM_API_HASH")
    if not api_id or not api_hash:
        raise ValueError("Set TELEGRAM_API_ID and TELEGRAM_API_HASH in .env.")
    ffmpeg = get_ffmpeg_exe()
    journal = args.output / ".telegram-pending.json"
    manifest = args.output / "dataset.csv"
    (args.output / "audio").mkdir(exist_ok=True)
    client = TelegramClient(str(args.output / "instinct"), int(api_id), api_hash,
                            flood_sleep_threshold=0)
    try:
        if args.recover_pending or args.finish_pending:
            await client.connect()
            if not await client.is_user_authorized():
                raise ValueError("Sign in before recovering the pending request.")
        else:
            await sign_in(client, args.qr_login)
        bot = await client.get_entity(BOT)
        if not bot.bot or (bot.username or "").lower() != BOT:
            raise ValueError("The Telegram account resolved to an unexpected destination.")
        pending = load_pending(journal)
        scope = rows[args.start_row - 1:args.end_row]
        queue = [row for row in scope if audio_path(row) not in done]
        if pending:
            if pending["bot_id"] != bot.id or pending["account_id"] != (await client.get_me()).id:
                raise ValueError("Pending request belongs to a different Telegram account or chat.")
            if f"audio/{pending['id']}.wav" in done:
                journal.unlink()
                pending = None
            elif not queue or (queue[0]["id"], queue[0]["teacher_text"]) != (pending["id"], pending["text"]):
                raise ValueError(f"Pending request {pending['id']} does not match the next row. "
                                 "Resume the previous range or use a separate output folder.")
        if (args.recover_pending or args.finish_pending) and (not pending or not pending.get("sent_id")):
            raise ValueError("No confirmed sent request to recover.")
        account_id = (await client.get_me()).id
        for index, row in enumerate(queue, start=1):
            if args.limit and index > args.limit:
                break
            started = time.monotonic()
            final = args.output / audio_path(row)
            if final.exists() and not pending:
                raise ValueError(f"Unindexed WAV exists: {final}")
            try:
                if not pending:
                    last = await client.get_messages(bot, limit=1)
                    pending = dict(id=row["id"], text=row["teacher_text"], bot_id=bot.id,
                                   account_id=account_id, before=last[0].id if last else 0)
                    save_pending(journal, pending)
                    try:
                        sent = await client.send_message(bot, row["teacher_text"], parse_mode=None,
                                                         link_preview=False)
                    except FloodWaitError:
                        journal.unlink()  # Telegram explicitly rejected this send.
                        raise
                    pending["sent_id"] = sent.id
                    save_pending(journal, pending)
                elif "sent_id" not in pending:
                    recent = await client.get_messages(bot, min_id=pending["before"], limit=30)
                    outgoing = [message for message in recent if message.out]
                    if len(outgoing) != 1 or outgoing[0].raw_text != pending["text"]:
                        raise ValueError("Uncertain send status. Check the pending request and Telegram before retrying.")
                    pending["sent_id"] = outgoing[0].id
                    save_pending(journal, pending)
                if args.recover_pending:
                    messages = await client.get_messages(bot, min_id=pending["sent_id"], limit=31)
                    if len(messages) >= 31:
                        raise ValueError("Too many later messages to identify a unique reply.")
                    candidates = [m for m in messages if not m.out and m.sender_id == bot.id
                                  and (m.voice or m.audio)
                                  and m.reply_to_msg_id in (None, pending["sent_id"])]
                    if not candidates:
                        raise ValueError("No matching bot recording.")
                    reply = await choose_audio_reply(client, candidates, pending["sent_id"], ffmpeg)
                else:
                    reply = await find_reply(client, bot, pending["sent_id"], args.timeout, ffmpeg)
                if pending.get("reply_id", reply.id) != reply.id:
                    raise ValueError("Possible reply changed since the previous run.")
                pending["reply_id"] = reply.id
                save_pending(journal, pending)
                if not final.exists():
                    source = await client.download_media(reply, file=bytes)
                    if not source:
                        raise ValueError(f"Audio download failed for {row['id']}.")
                    temp = final.with_suffix(".partial.wav")
                    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                                    "-i", "pipe:0", "-ac", "1", "-ar", "48000",
                                    "-c:a", "pcm_s16le", str(temp)], input=source, check=True)
                    verify_wav(temp)
                    replace_with_retry(temp, final)
                seconds = verify_wav(final)
                commit(manifest, records, row)
                journal.unlink()
                pending = None
                print(f"{len(records)}/{len(rows)} {row['id']} | WAV {seconds:.1f}s | cycle "
                      f"{time.monotonic() - started:.1f}s", flush=True)
                if args.recover_pending or args.finish_pending:
                    return
                await asyncio.sleep(5)
            except FloodWaitError as error:
                raise ValueError(f"Telegram requested a wait of {error.seconds} seconds. "
                                 "Collection stopped; respect the wait before restarting.") from error
    finally:
        await client.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "batch-10h.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="New recordings to collect; 0 means all.")
    parser.add_argument("--start-row", type=int, default=1,
                        help="First data row in JSONL order (1-based, inclusive).")
    parser.add_argument("--end-row", type=int,
                        help="Last data row in JSONL order (inclusive); defaults to the end.")
    parser.add_argument("--choose-range", action="store_true",
                        help="Prompt for a range and default to a range-specific output folder.")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="Maximum wait for a reply in seconds (default: %(default)s).")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and existing files offline.")
    parser.add_argument("--repair-manifest", action="store_true",
                        help="Finalize a staged CSV locally without contacting Telegram.")
    parser.add_argument("--qr-login", action="store_true", help="Sign in locally with a Telegram QR code.")
    parser.add_argument("--recover-pending", action="store_true",
                        help="Save only the pending reply after manually confirming its audio matches.")
    parser.add_argument("--finish-pending", action="store_true",
                        help="Save the pending reply using ordinary matching, without sending anything.")
    args = parser.parse_args()
    if args.limit < 0 or args.timeout < 5:
        parser.error("--limit must be nonnegative and --timeout at least 5 seconds.")
    try:
        if args.choose_range:
            with args.input.open(encoding="utf-8-sig") as source:
                total = sum(bool(line.strip()) for line in source)
            first = input(f"First row [1-{total}]: ").strip()
            last = input(f"Last row [Enter = {total}]: ").strip()
            args.start_row = int(first)
            args.end_row = int(last) if last else total
            if args.output is None:
                args.output = ROOT / f"production-rows-{args.start_row}-{args.end_row}"
            print(f"Output: {args.output}", flush=True)
        if args.output is None:
            args.output = ROOT / "production-10h"
        rows, records, done = read_queue(args.input, args.output)
        end = args.end_row if args.end_row is not None else len(rows)
        if not 1 <= args.start_row <= end <= len(rows):
            parser.error(f"Expected 1 <= --start-row <= --end-row <= {len(rows)}.")
        print(f"{len(done)}/{len(rows)} verified WAV files; {len(rows) - len(done)} pending.", flush=True)
        if args.start_row != 1 or args.end_row is not None:
            scope = rows[args.start_row - 1:end]
            remaining = [row for row in scope if audio_path(row) not in done]
            next_id = remaining[0]["id"] if remaining else "none"
            print(f"Rows {args.start_row}-{end}: {len(remaining)}/{len(scope)} pending; "
                  f"next ID: {next_id}.", flush=True)
        if args.dry_run or len(done) == len(rows):
            return
        import msvcrt

        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".telegram-lock").open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError("Another collector is already using this output folder.") from error
            rows, records, done = read_queue(args.input, args.output)
            recover_staged_manifest(args.output, rows, records, done)
            if args.repair_manifest:
                return
            rows, records, done = read_queue(args.input, args.output)
            asyncio.run(collect(args, rows, records, done))
    except (EOFError, OSError, ValueError, subprocess.SubprocessError, wave.Error) as error:
        parser.exit(1, f"Stopped: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Restart to resume from the saved checkpoint.\n")


if __name__ == "__main__":
    main()
