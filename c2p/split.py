"""Cutting one long recording into training clips, from Whisper's word timings.

A clip closes at the end of a sentence (once it is 1.5 s long), at a pause of a quarter second (once it is 2.5 s
long), and never runs past 8 s. These rules cut the B70 test recording (4.6 min, one reader) into 51 clips that
trained a voice (2026-12-20). Words Whisper gave under 50% are listed for review.
"""
from __future__ import annotations

MAX_S = 8.0
MIN_S = 1.0  # shorter pieces (a lone "Thanks.") are left out
UNSURE = 0.5


def group(words: list[dict]) -> list[list[dict]]:
    """Words ({start, end, word, prob}) into clips."""
    clips, cur = [], []
    for i, w in enumerate(words):
        if cur and w["end"] - cur[0]["start"] > MAX_S:
            clips.append(cur)
            cur = []
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None:
            break
        dur, gap = w["end"] - cur[0]["start"], nxt["start"] - w["end"]
        if (w["word"].strip()[-1:] in ".?!" and dur >= 1.5 and gap >= 0.1) or (gap >= 0.25 and dur >= 2.5):
            clips.append(cur)
            cur = []
    if cur:
        clips.append(cur)
    return clips


def cut(clips: list[list[dict]], total_s: float) -> list[dict]:
    """Where to cut each clip (a little of the pause on each side, never into the next clip), its text and the words
    Whisper was unsure of."""
    out = []
    for n, c in enumerate(clips):
        prev_end = clips[n - 1][-1]["end"] if n else 0.0
        next_start = clips[n + 1][0]["start"] if n + 1 < len(clips) else total_s
        a = max(c[0]["start"] - 0.15, (prev_end + c[0]["start"]) / 2, 0.0)
        b = min(c[-1]["end"] + 0.25, (c[-1]["end"] + next_start) / 2, total_s)
        out.append({"start": a, "end": b, "text": " ".join("".join(w["word"] for w in c).split()),
                    "unsure": [w["word"].strip() for w in c if w["prob"] < UNSURE]})
    return out
