"""Make metadata.csv for a folder of recorded clips, so it can be zipped and uploaded as your own recordings.

    ./make-metadata.sh FOLDER [--script SCRIPT.csv] [--zip VOICE.zip] [--force]

Clips are the audio files in FOLDER (and in FOLDER/wav or FOLDER/wavs), one sentence each, taken in name order
(clip_2 before clip_10). The bundled Whisper writes down what each one says, and every clip is checked:
  left out   unreadable, under MIN_S seconds, no speech heard, or (with --script) not saying its line
  to check   words Whisper was unsure of, over MAX_S seconds, distorted or very quiet
Writes FOLDER/metadata.csv ("clip_id|text") and FOLDER/metadata-review.txt (what was left out and what to listen
to). With --script (a metadata.csv you read from, such as the app's sample), a clip named after a line
(clip_0001.wav for clip_0001|…) gets the script's text when it says that line. With --zip, also writes a .zip the
app imports: metadata.csv and wav/<clip_id>.wav, so clips that are not .wav or whose names the app cannot use
(spaces, brackets) are converted and renamed there. Nothing it reads is overwritten.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from . import asr, audio, pipeline, split, transcript

AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".aac"}


def _natural(p: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


def find_clips(folder: Path) -> list[Path]:
    found = [p for d in (folder, folder / "wav", folder / "wavs") if d.is_dir()
             for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO]
    return sorted(found, key=lambda p: (_natural(p), str(p)))


def _clip_id(path: Path, taken: set[str]) -> str:
    """The file's name without extension, made usable as a clip id (letters, digits, _ . -) and unique. It never ends
    in .wav: the app reads "take.wav|…" as clip take (take.wav.mp3 would otherwise be looked for as wav/take.wav)."""
    base = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem))[:100]
    base = re.sub(r"(?:[._]*\.wav)+[._]*$", "", base, flags=re.I).strip("_.") or "clip"
    cid, n = base, 2
    while cid in taken:
        cid, n = f"{base}_{n}", n + 1
    taken.add(cid)
    return cid


def clip_ids(files: list[Path]) -> list[str]:
    taken: set[str] = set()
    return [_clip_id(p, taken) for p in files]


def read_script(path: Path) -> dict[str, str]:
    """A metadata.csv to compare against: clip_id|text per line."""
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        cid, _, text = line.partition("|")
        if cid.strip() and text.strip():
            out[cid.strip().removesuffix(".wav")] = " ".join(text.replace("|", " ").split())  # the app keeps 1 field
    return out


def _read(path: Path, tmp: Path):
    try:
        return audio.read_mono(path)
    except Exception:  # mp3, m4a…: decode with ffmpeg or PyAV
        wav = tmp / "decoded.wav"
        audio.to_wav(path, wav, max_seconds=3600.0)  # its default stops at 90 s; a long clip is noted, not cut
        return audio.read_mono(wav)


def review(folder: Path, words_fn=None, script: dict[str, str] | None = None, log=lambda s: None) -> list[dict]:
    """One row per clip: file, id, text (for metadata.csv), heard, seconds, keep, notes."""
    files, rows = find_clips(folder), []
    with tempfile.TemporaryDirectory() as tmp:
        for n, (path, cid) in enumerate(zip(files, clip_ids(files)), 1):
            row = {"file": path, "id": cid, "text": "", "heard": "", "seconds": 0.0,
                   "keep": False, "notes": []}
            _check(row, Path(tmp), words_fn or asr.words, script)
            rows.append(row)
            log(f"[{n}/{len(files)}] {row['id']}: " + ("ok" if row["keep"] and not row["notes"] else
                                                       "check" if row["keep"] else "left out"))
    return rows


def _check(row: dict, tmp: Path, words_fn, script: dict[str, str] | None) -> None:
    try:
        wav, sr = _read(row["file"], tmp)
    except Exception as e:
        row["notes"].append(f"could not be read as audio ({str(e)[:80]})")
        return
    row["seconds"] = round(len(wav) / sr, 2)
    if row["seconds"] < pipeline.MIN_S:
        row["notes"].append(f"under {pipeline.MIN_S} s long")
        return
    try:
        words = words_fn(wav, sr)
    except Exception as e:  # one bad clip should not lose the others
        row["notes"].append(f"could not be written down ({str(e)[:80]})")
        return
    row["heard"] = " ".join("".join(w["word"] for w in words).replace("|", " ").split())
    expected = (script or {}).get(row["id"])
    if not row["heard"]:
        row["notes"].append("no speech heard")
        return
    if expected is not None and transcript.wer(expected, row["heard"]) > pipeline.MAX_WER:
        row["notes"].append(f'says "{row["heard"]}" but the script says "{expected}"')
        return
    row["keep"], row["text"] = True, expected if expected is not None else row["heard"]
    if script is not None and expected is None:
        row["notes"].append("not in the script: uses what Whisper heard")
    unsure = [w["word"].strip() for w in words if w["prob"] < split.UNSURE]
    if unsure and expected is None:  # a script line is the text; Whisper's doubts about it do not matter
        row["notes"].append("unsure of: " + ", ".join(unsure))
    if row["seconds"] > pipeline.MAX_S:
        row["notes"].append(f"over {pipeline.MAX_S:.0f} s: shorter clips train better")
    codes = {i.code for i in audio.check_quality(wav, sr).issues}
    if codes & {"clipped", "clipping"}:
        row["notes"].append("distorted (too loud)")
    if "too_quiet" in codes:
        row["notes"].append("very quiet")


def write(folder: Path, rows: list[dict], zip_path: Path | None = None) -> str:
    """Write metadata.csv, metadata-review.txt and (optionally) the .zip. Returns the summary."""
    out = folder / "metadata.csv"
    kept = [r for r in rows if r["keep"]]
    out.write_text("".join(f"{r['id']}|{r['text']}\n" for r in kept), encoding="utf-8")
    minutes = sum(r["seconds"] for r in kept) / 60
    left, check = [r for r in rows if not r["keep"]], [r for r in kept if r["notes"]]
    summary = (f"{len(rows)} clips: {len(kept)} in metadata.csv ({minutes:.1f} minutes of speech), {len(left)} left "
               f"out, {len(check)} to check.")
    enough = (f"Enough to train: at least {pipeline.MIN_CLIPS} clips are needed; 300 or more is better."
              if len(kept) >= pipeline.MIN_CLIPS else
              f"Not enough to train yet: {len(kept)} clips is fewer than {pipeline.MIN_CLIPS}.")
    lines = [summary, enough, ""]
    if left:
        lines += ["Left out:"] + [f"  {r['file'].name}: {'; '.join(r['notes'])}" for r in left] + [""]
    if check:
        lines += ["Listen to these and correct their line in metadata.csv if it is wrong (then run again with --zip "
                  "VOICE.zip and without --force to pack the corrected file):"]
        lines += [f"  {r['id']} ({r['file'].name}): {r['text']}  [{'; '.join(r['notes'])}]" for r in check] + [""]
    (folder / "metadata-review.txt").write_text("\n".join(lines), encoding="utf-8")
    if zip_path:
        _write_zip(zip_path, out.read_text(encoding="utf-8"), [(r["id"], r["file"]) for r in kept])
    return summary + "\n" + enough


def _write_zip(zip_path: Path, csv_text: str, clips: list[tuple[str, Path]]) -> None:
    """The .zip the app imports: metadata.csv and wav/<clip_id>.wav (16-bit)."""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata.csv", csv_text)
        for cid, path in clips:
            wav, sr = _read(path, Path(tmp))
            sf.write(str(Path(tmp) / "clip.wav"), wav, sr, subtype="PCM_16")
            z.write(Path(tmp) / "clip.wav", f"wav/{cid}.wav")


def pack(folder: Path, zip_path: Path) -> tuple[str, int]:
    """Zip FOLDER/metadata.csv as it is now (after your corrections) with its clips. Whisper does not run."""
    files = find_clips(folder)
    by_id = dict(zip(clip_ids(files), files))
    text = (folder / "metadata.csv").read_text(encoding="utf-8-sig")
    clips, missing = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) != 2 or not parts[1].strip():
            return f"metadata.csv line {n} is not clip_id|text: {line[:80]!r}", 2
        cid = parts[0].strip()
        cid = cid[:-4] if cid.lower().endswith(".wav") else cid
        (clips.append((cid, by_id[cid])) if cid in by_id else missing.append(cid))
    if missing:
        return (f"{len(missing)} lines of metadata.csv name no clip in {folder}, e.g. {', '.join(missing[:3])}. "
                "Fix those lines, or run with --force to write metadata.csv again."), 2
    _write_zip(zip_path, text, clips)
    note = "" if len(clips) >= pipeline.MIN_CLIPS else f" The app needs at least {pipeline.MIN_CLIPS} clips."
    return f"Packed metadata.csv as it is ({len(clips)} clips) into {zip_path}; Whisper did not run.{note}", 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="make-metadata", description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help="folder of clips (or with a wav/ folder inside)")
    ap.add_argument("--script", type=Path, help="metadata.csv you read from: check each clip says its line")
    ap.add_argument("--zip", type=Path, help="also write a .zip ready to upload to the app")
    ap.add_argument("--force", action="store_true", help="overwrite an existing metadata.csv")
    a = ap.parse_args(argv)
    if a.zip and not a.force and not a.script and (a.folder / "metadata.csv").exists():  # pack your corrections
        problem = _zip_problem(a, find_clips(a.folder))
        if problem:
            print(problem, file=sys.stderr)
            return 2
        message, code = pack(a.folder, a.zip)
        print(message, file=sys.stderr if code else sys.stdout)
        return code
    problem, script = _before_whisper(a)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    rows = review(a.folder, script=script, log=print)
    print(write(a.folder, rows, zip_path=a.zip))
    print(f"Wrote {a.folder / 'metadata.csv'} and {a.folder / 'metadata-review.txt'}" +
          (f", and {a.zip}" if a.zip else ""))
    renamed = [r for r in rows if r["keep"] and (r["file"].suffix.lower() != ".wav" or r["file"].stem != r["id"])]
    if renamed and not a.zip:
        print(f"{len(renamed)} clips are not .wav or were renamed (e.g. {renamed[0]['file'].name} → "
              f"{renamed[0]['id']}): add --zip VOICE.zip for a file the app imports.")
    return 0


def _before_whisper(a) -> tuple[str, dict[str, str] | None]:
    """Everything that would make the run pointless or overwrite something, checked before any clip is heard."""
    files, out = find_clips(a.folder), a.folder / "metadata.csv"
    if not files:
        return f"No audio files in {a.folder} (or its wav/ folder).", None
    if a.script and not a.script.is_file():
        return f"No script at {a.script}.", None
    if a.script and a.script.resolve() in {out.resolve(), (a.folder / "metadata-review.txt").resolve()}:
        return (f"{a.script} is a file this writes: rename it (e.g. script.csv) and pass that as --script."), None
    if out.exists() and not a.force:
        return (f"{out} already exists; add --force to replace it. If it is the script you read from, rename it and "
                "pass it as --script."), None
    if _zip_problem(a, files):
        return _zip_problem(a, files), None
    if not a.script:
        return "", None
    script = read_script(a.script)
    if not script:
        return f"No clip_id|text lines in {a.script}: use a metadata.csv such as the app's sample.", None
    ids = clip_ids(files)
    if not set(ids) & script.keys():
        return (f"No clip is named after a line of {a.script} (clips: {', '.join(ids[:2])}…; script: "
                f"{', '.join(list(script)[:2])}…). Name each clip after the line it says, e.g. "
                f"{next(iter(script))}.wav."), None
    return "", script


def _zip_problem(a, files: list[Path]) -> str:
    if not a.zip:
        return ""
    if not files:
        return f"No audio files in {a.folder} (or its wav/ folder)."
    mine = {p.resolve() for p in files} | {(a.folder / n).resolve() for n in ("metadata.csv", "metadata-review.txt")}
    if a.zip.resolve() in mine | ({a.script.resolve()} if a.script else set()):
        return f"--zip {a.zip} is one of the files this reads or writes; choose another name."
    if a.zip.exists() and not a.force:
        return f"{a.zip} already exists; add --force to replace it."
    return ""


if __name__ == "__main__":
    sys.exit(main())
