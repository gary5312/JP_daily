#!/usr/bin/env python3
"""
Generate natural Japanese Neural TTS MP3 files for 旅する日本語・47都道府県口語手帖.

Uses Microsoft Edge Neural TTS (edge-tts, free & no API key required) with
speaker-aware voice casting:
  - Dialogue female speaker: ja-JP-NanamiNeural (natural gentle young female)
  - Dialogue male speaker:   ja-JP-KeitaNeural  (natural young male)
  - Vocab & SRS flashcards:  ja-JP-NanamiNeural (+4Hz, +3% bright, cheerful young female)

Also backfills vocabulary & example MP3s for past weeks found in git history
of `data.json`, so cross-week SRS flashcard reviews always use Neural MP3 audio.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data.json"
AUDIO_DIR = REPO_ROOT / "audio"
MANIFEST_PATH = AUDIO_DIR / "manifest.json"

FEMALE_VOICE = "ja-JP-NanamiNeural"
MALE_VOICE = "ja-JP-KeitaNeural"

# Bright, sweet, lively young female tuning for vocabulary & SRS flashcards
VOCAB_VOICE = "ja-JP-NanamiNeural"
VOCAB_PITCH = "+4Hz"
VOCAB_RATE = "+3%"

# Common Japanese speaker names used in dialogues for natural gender casting
FEMALE_NAMES = {
    "カナ", "マユ", "サキ", "アイ", "ミオ", "リナ", "ユナ",
    "ミサキ", "ハルカ", "アオイ", "ユイ", "ミナ", "ナナ",
    "サクラ", "ヒナ", "メイ", "アヤ", "アヤカ", "ユウカ", "モモ",
    "コハル", "アンナ", "エミ", "エミリ", "カエデ", "リノ", "マナ",
    "チヒロ", "ナオミ", "リコ", "ナツキ", "マホ", "ミク", "ユリカ",
    "レイナ", "シオリ", "アカネ", "ホノカ", "ココロ", "ユメ", "ノゾミ",
    "アミ", "エリ", "サヤ", "チカ", "マイ", "ミキ", "ユキ", "モエ",
    "アカリ", "ヒカリ", "スズ", "ツムギ", "ハナ", "サオリ", "メグミ",
}

MALE_NAMES = {
    "リョウ", "タツヤ", "ケンジ", "ショウタ", "ヒロ", "コウタ", "ハヤト",
    "ユウキ", "レン", "ソウタ", "ケント", "リク", "タクミ", "カズキ",
    "ダイキ", "タイチ", "ユウト", "ハルト", "ソラ", "シン", "ユウタ",
    "カイト", "マサト", "リョウスケ", "ケンタ", "シュン", "ダイスケ",
    "ショウ", "コウキ", "ナオキ", "ユウマ", "トモヤ", "タクヤ", "ユウヤ",
    "マコト", "コウジ", "ツバサ", "アツシ", "テツヤ", "ケイタ", "ヒビキ",
    "イッキ", "リュウ", "タケル", "ワタル", "ミナト", "アキラ",
}


def clean_tts_text(text: str) -> str:
    """Clean display-only annotations like (笑) before sending to TTS."""
    cleaned = re.sub(r"[（(]笑[)）]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def guess_gender(name: str) -> str | None:
    n = (name or "").strip()
    if n in FEMALE_NAMES:
        return "F"
    if n in MALE_NAMES:
        return "M"
    if n.endswith(("コ", "ミ", "カ", "ナ", "ノ", "ホ", "ネ", "リ", "ユ")):
        return "F"
    if n.endswith(("タ", "ト", "キ", "ヤ", "ジ", "スケ", "ロウ", "オ")):
        return "M"
    return None


def assign_day_voices(day_obj: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Assign (voice_name, pitch) to each speaker in a day's dialogue."""
    speakers: list[str] = []
    for line in day_obj.get("dialogue", []):
        sp = (line.get("speaker") or "").strip()
        if sp and sp not in speakers:
            speakers.append(sp)

    cb_partner = (day_obj.get("catchball", {}).get("partnerName") or "").strip()
    if cb_partner and cb_partner not in speakers:
        speakers.append(cb_partner)

    casting: dict[str, tuple[str, str]] = {}
    if not speakers:
        return casting

    if len(speakers) == 1:
        g = guess_gender(speakers[0])
        casting[speakers[0]] = (MALE_VOICE, "+0Hz") if g == "M" else (FEMALE_VOICE, "+0Hz")
        return casting

    g0 = guess_gender(speakers[0])
    g1 = guess_gender(speakers[1])

    if g0 == "F" and g1 == "M":
        casting[speakers[0]] = (FEMALE_VOICE, "+0Hz")
        casting[speakers[1]] = (MALE_VOICE, "+0Hz")
    elif g0 == "M" and g1 == "F":
        casting[speakers[0]] = (MALE_VOICE, "+0Hz")
        casting[speakers[1]] = (FEMALE_VOICE, "+0Hz")
    elif g0 == "F" and g1 == "F":
        casting[speakers[0]] = (FEMALE_VOICE, "+2Hz")
        casting[speakers[1]] = (FEMALE_VOICE, "-3Hz")
    elif g0 == "M" and g1 == "M":
        casting[speakers[0]] = (MALE_VOICE, "+2Hz")
        casting[speakers[1]] = (MALE_VOICE, "-3Hz")
    else:
        if g0 == "M" or g1 == "F":
            casting[speakers[0]] = (MALE_VOICE, "+0Hz")
            casting[speakers[1]] = (FEMALE_VOICE, "+0Hz")
        else:
            casting[speakers[0]] = (FEMALE_VOICE, "+0Hz")
            casting[speakers[1]] = (MALE_VOICE, "+0Hz")

    for idx, sp in enumerate(speakers[2:], start=2):
        g = guess_gender(sp)
        if g == "M":
            casting[sp] = (MALE_VOICE, "+0Hz")
        else:
            casting[sp] = (FEMALE_VOICE, "+0Hz" if idx % 2 == 0 else "-2Hz")

    return casting


def build_vocab_tasks(data: dict[str, Any]) -> list[dict[str, str]]:
    """Build vocabulary & example sentence tasks (bright young female voice)."""
    week_id = data.get("weekId") or "current"
    tasks: list[dict[str, str]] = []
    for day_obj in data.get("days", []):
        day_num = day_obj["day"]
        for idx, v in enumerate(day_obj.get("vocab", [])):
            word = (v.get("word") or "").strip()
            if word:
                tasks.append({
                    "key": f"vocab:{week_id}:d{day_num}:v{idx}:w",
                    "relPath": f"audio/{week_id}/d{day_num}_v{idx}_w.mp3",
                    "text": word,
                    "ttsText": clean_tts_text(word),
                    "voice": VOCAB_VOICE,
                    "pitch": VOCAB_PITCH,
                    "rate": VOCAB_RATE,
                    "speaker": "vocab_tutor",
                })
            ex = (v.get("exampleJp") or "").strip()
            if ex:
                tasks.append({
                    "key": f"vocab:{week_id}:d{day_num}:v{idx}:ex",
                    "relPath": f"audio/{week_id}/d{day_num}_v{idx}_ex.mp3",
                    "text": ex,
                    "ttsText": clean_tts_text(ex),
                    "voice": VOCAB_VOICE,
                    "pitch": VOCAB_PITCH,
                    "rate": VOCAB_RATE,
                    "speaker": "vocab_tutor",
                })
    return tasks


def build_tasks(data: dict[str, Any]) -> list[dict[str, str]]:
    """Collect all audio synthesis tasks for the current week in data.json."""
    week_id = data.get("weekId") or "current"
    tasks: list[dict[str, str]] = []

    for day_obj in data.get("days", []):
        day_num = day_obj["day"]
        casting = assign_day_voices(day_obj)
        speakers = list(casting.keys())

        # 1. Dialogue lines
        for idx, line in enumerate(day_obj.get("dialogue", [])):
            jp = (line.get("jp") or "").strip()
            if not jp:
                continue
            sp = (line.get("speaker") or "").strip()
            voice, pitch = casting.get(sp, (FEMALE_VOICE, "+0Hz"))
            tasks.append({
                "key": f"dialogue:{week_id}:d{day_num}:l{idx}",
                "relPath": f"audio/{week_id}/d{day_num}_l{idx}.mp3",
                "text": jp,
                "ttsText": clean_tts_text(jp),
                "voice": voice,
                "pitch": pitch,
                "rate": "+0%",
                "speaker": sp,
            })

        # 2. Catchball partner prompt (same voice as partner in dialogue)
        cb = day_obj.get("catchball") or {}
        partner_name = (cb.get("partnerName") or "").strip()
        partner_line = (cb.get("partnerLineJp") or "").strip()
        partner_voice, partner_pitch = casting.get(partner_name, (FEMALE_VOICE, "+0Hz"))
        if partner_line:
            tasks.append({
                "key": f"catchball:{week_id}:d{day_num}",
                "relPath": f"audio/{week_id}/d{day_num}_cb.mp3",
                "text": partner_line,
                "ttsText": clean_tts_text(partner_line),
                "voice": partner_voice,
                "pitch": partner_pitch,
                "rate": "+0%",
                "speaker": partner_name or "partner",
            })

        # 3. Catchball reference replies (other speaker's voice)
        reply_speakers = [s for s in speakers if s != partner_name]
        if reply_speakers:
            reply_voice, reply_pitch = casting[reply_speakers[0]]
        else:
            reply_voice = MALE_VOICE if partner_voice == FEMALE_VOICE else FEMALE_VOICE
            reply_pitch = "+0Hz"

        for idx, rep in enumerate(cb.get("referenceReplies", [])):
            rep_jp = (rep.get("jp") or "").strip()
            if rep_jp:
                tasks.append({
                    "key": f"reply:{week_id}:d{day_num}:r{idx}",
                    "relPath": f"audio/{week_id}/d{day_num}_r{idx}.mp3",
                    "text": rep_jp,
                    "ttsText": clean_tts_text(rep_jp),
                    "voice": reply_voice,
                    "pitch": reply_pitch,
                    "rate": "+0%",
                    "speaker": reply_speakers[0] if reply_speakers else "user",
                })

    # 4. Current week vocabulary & example sentences
    tasks.extend(build_vocab_tasks(data))
    return tasks


def load_historical_weeks(current_week_id: str) -> list[dict[str, Any]]:
    """Read unique past weeks of data.json from git history for cross-week SRS audio."""
    try:
        out = subprocess.check_output(
            ["git", "log", "--format=%H", "--", "data.json"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    seen_weeks: set[str] = {current_week_id}
    historical: list[dict[str, Any]] = []
    for sha in out.splitlines():
        sha = sha.strip()
        if not sha:
            continue
        try:
            raw = subprocess.check_output(
                ["git", "show", f"{sha}:data.json"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            doc = json.loads(raw)
        except Exception:
            continue
        wid = doc.get("weekId")
        if wid and wid not in seen_weeks:
            seen_weeks.add(wid)
            historical.append(doc)
    return historical


def task_hash(task: dict[str, str]) -> str:
    payload = f"{task['ttsText']}|{task['voice']}|{task['pitch']}|{task.get('rate', '+0%')}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


async def synthesize_one(
    sem: asyncio.Semaphore,
    task: dict[str, str],
    out_path: Path,
    retries: int = 3,
) -> None:
    import edge_tts  # Imported lazily so --dry-run works without network/package

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".mp3.tmp")

    async with sem:
        for attempt in range(1, retries + 1):
            try:
                communicate = edge_tts.Communicate(
                    text=task["ttsText"],
                    voice=task["voice"],
                    pitch=task["pitch"],
                    rate=task.get("rate", "+0%"),
                )
                await communicate.save(str(tmp_path))
                size = tmp_path.stat().st_size if tmp_path.exists() else 0
                if size < 500:
                    raise RuntimeError(f"Generated audio too small ({size} bytes)")
                tmp_path.replace(out_path)
                return
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                if attempt == retries:
                    raise RuntimeError(f"Failed TTS for {task['key']} after {retries} attempts: {exc}") from exc
                await asyncio.sleep(1.5 * attempt)


async def run_generation(force: bool = False, dry_run: bool = False, concurrency: int = 4) -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}")

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    week_id = data.get("weekId") or "current"

    current_tasks = build_tasks(data)
    historical_docs = load_historical_weeks(week_id)
    historical_tasks: list[dict[str, str]] = []
    for hdoc in historical_docs:
        historical_tasks.extend(build_vocab_tasks(hdoc))

    all_tasks = historical_tasks + current_tasks  # Current week overwrites byText if identical

    manifest: dict[str, Any] = {
        "version": 2,
        "engine": "edge-tts",
        "voices": {
            "female": FEMALE_VOICE,
            "male": MALE_VOICE,
            "vocab": f"{VOCAB_VOICE} ({VOCAB_PITCH}, {VOCAB_RATE})",
        },
        "weeks": [],
        "updatedAt": "",
        "byKey": {},
        "byText": {},
        "hashes": {},
    }
    if MANIFEST_PATH.exists():
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                manifest["byKey"] = dict(old.get("byKey") or {})
                manifest["byText"] = dict(old.get("byText") or {})
                manifest["hashes"] = dict(old.get("hashes") or {})
                manifest["weeks"] = list(old.get("weeks") or [])
        except Exception:
            pass

    if dry_run:
        print(f"[DRY RUN] current weekId={week_id} ({len(current_tasks)} clips)")
        print(f"[DRY RUN] historical weeks={[d.get('weekId') for d in historical_docs]} ({len(historical_tasks)} SRS vocab clips)")
        print(f"[DRY RUN] total tasks={len(all_tasks)}")
        for d in data.get("days", []):
            casting = assign_day_voices(d)
            print(f"  Day {d['day']} ({d['prefecture']}): {casting}")
        print(f"Vocab/SRS voice: {VOCAB_VOICE} pitch={VOCAB_PITCH} rate={VOCAB_RATE}")
        return

    to_generate: list[tuple[dict[str, str], Path, str]] = []
    skipped = 0
    for t in all_tasks:
        out_path = REPO_ROOT / t["relPath"]
        h = task_hash(t)
        if not force and out_path.exists() and out_path.stat().st_size >= 500 and manifest["hashes"].get(t["key"]) == h:
            skipped += 1
        else:
            to_generate.append((t, out_path, h))

    print(
        f"Total clips={len(all_tasks)} (current={len(current_tasks)}, historical SRS={len(historical_tasks)}) "
        f"| to_generate={len(to_generate)}, cached={skipped}"
    )

    sem = asyncio.Semaphore(concurrency)
    await asyncio.gather(*(synthesize_one(sem, t, p) for t, p, _ in to_generate))

    current_rel_paths = set()
    for t in all_tasks:
        manifest["byKey"][t["key"]] = t["relPath"]
        manifest["byText"][t["text"]] = t["relPath"]
        manifest["hashes"][t["key"]] = task_hash(t)
        if t["relPath"].startswith(f"audio/{week_id}/"):
            current_rel_paths.add(t["relPath"])

    # Clean stale files only inside current week folder
    week_dir = AUDIO_DIR / week_id
    if week_dir.exists():
        for mp3 in week_dir.glob("*.mp3"):
            rel = mp3.relative_to(REPO_ROOT).as_posix()
            if rel not in current_rel_paths:
                mp3.unlink()

    for wid in [d.get("weekId") for d in historical_docs] + [week_id]:
        if wid and wid not in manifest["weeks"]:
            manifest["weeks"].append(wid)
    manifest["weeks"] = sorted(set(manifest["weeks"]))
    manifest["updatedAt"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} (weeks={manifest['weeks']}, keys={len(manifest['byKey'])}, texts={len(manifest['byText'])}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Neural TTS MP3 files for JP_daily.")
    parser.add_argument("--force", action="store_true", help="Regenerate all clips.")
    parser.add_argument("--dry-run", action="store_true", help="Preview voice casting and task count without network calls.")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent TTS requests.")
    args = parser.parse_args()
    asyncio.run(run_generation(force=args.force, dry_run=args.dry_run, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
