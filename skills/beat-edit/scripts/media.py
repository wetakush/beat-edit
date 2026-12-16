"""Local audio analysis, contact sheets and shot suggestions."""

import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

RATE = 48000
cv2.setNumThreads(3)


def file(path):
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"Local file missing: {p}")
    return p


def check_tools():
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise RuntimeError("Missing: " + ", ".join(missing))


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sound(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(file(path)),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    a = np.frombuffer(raw, "<f4")
    if len(a) < RATE // 5:
        raise ValueError("Need at least 0.2 s of audio")
    return a


def analyze(a):
    """Spectral flux. Keep the 5 ms timebase independent of output fps."""
    win = 2048
    hop = 240
    # Pad the leading edge so attacks starting on sample zero have a baseline.
    padding = 16 * hop
    padded = np.pad(a, (padding, 0))
    rows = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop]
    taper = np.hanning(win).astype("f")
    curves = []
    last = None
    for i in range(0, len(rows), 512):
        spec = np.abs(np.fft.rfft(rows[i : i + 512] * taper, axis=1)[:, :800]) ** 0.67
        if last is not None:
            spec = np.concatenate([last, spec])
        flux = np.maximum(spec[2:] - spec[:-2], 0)
        curves.append(np.stack([flux.sum(1), flux[:, :8].sum(1)], axis=1))
        last = spec[-2:]
    v = np.concatenate(curves)
    f = v[:, 0]
    if f.max() < 1e-4:
        return []
    # Combine global and local thresholds, reject duplicate transients within 110ms.
    median = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(f, 40, mode="edge"), 81), axis=1
    )
    score = f - median
    ids = np.flatnonzero(
        (score > max(0.04 * f.max(), 0.30 * np.percentile(f, 75)))
        & (f > np.roll(f, 1))
        & (f >= np.roll(f, -1))
    )
    picked = []
    used = np.zeros(len(f), bool)
    for i in ids[np.argsort(-score[ids])]:
        if used[i]:
            continue
        used[max(0, i - 21) : i + 22] = True
        picked.append(int(i))
    bass = max(float(v[:, 1].max()), 0.000001)

    def timestamp(i):
        # A long analysis window can anticipate a clean attack by one video frame.
        # Only snap to waveform onset after a quiet lead-in. Leave dense mixes alone.
        center = (i + 1) * hop + win // 2
        step = RATE // 1000
        start = max(0, center - 16 * step)
        window = padded[start : center + 20 * step]
        peak = np.max(np.abs(window))
        if peak > 0 and np.max(np.abs(window[: 6 * step])) < 0.035 * peak:
            crossing = np.flatnonzero(np.abs(window) >= peak * 0.18)
            if len(crossing):
                center = start + int(crossing[0])
        return round(max(0, center - padding) / RATE, 5)

    return [
        {
            "t": timestamp(i),
            "strength": round(float(f[i] / f.max()), 4),
            "bass": round(float(v[i, 1]) / bass, 4),
        }
        for i in sorted(picked)
    ]


def capture(path):
    cap = cv2.VideoCapture(str(file(path)))
    if not cap.isOpened():
        raise ValueError(f"Could not decode {path}")
    return cap


def sheet(items, path, cols=4):
    if not items:
        return
    h, w = items[0][0].shape[:2]
    canvas = np.full(
        (math.ceil(len(items) / cols) * (h + 28), cols * (w + 3), 3), 16, np.uint8
    )
    for i, (pic, title) in enumerate(items):
        y = i // cols * (h + 28)
        x = i % cols * (w + 3)
        canvas[y : y + h, x : x + w] = pic
        cv2.putText(
            canvas,
            title,
            (x + 4, y + h + 18),
            cv2.FONT_HERSHEY_DUPLEX,
            0.46,
            (164, 227, 255),
            1,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(path), canvas):
        raise OSError(str(path))


def thumb(pic, w=288, h=162):
    ph, pw = pic.shape[:2]
    scale = min(w / pw, h / ph)
    x, y = max(1, round(scale * pw)), max(1, round(scale * ph))
    res = np.full((h, w, 3), 8, np.uint8)
    left, top = (w - x) // 2, (h - y) // 2
    res[top : top + y, left : left + x] = cv2.resize(
        pic, (x, y), interpolation=cv2.INTER_LINEAR
    )
    return res


def inspect_video(path, sid, out):
    cap = capture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:
        raise ValueError(f"Invalid frame rate for {path}")
    previous = None
    diffs = []
    levels = []
    shots = []
    try:
        while True:
            ok, pic = cap.read()
            if not ok:
                break
            small = cv2.resize(pic, (64, 36), interpolation=cv2.INTER_AREA)
            levels.append(float(small.mean()))
            if previous is not None:
                diffs.append(float(cv2.absdiff(small, previous).mean()))
            previous = small
    finally:
        cap.release()
    total = len(levels)
    if not total:
        raise ValueError(f"Empty source {path}")
    bounds = [0]
    for i, score in enumerate(diffs):
        if (
            score > 10
            and score > 2.65 * np.median(diffs[max(0, i - 4) : i + 5])
            and i + 1 - bounds[-1] >= 3
        ):
            bounds.append(i + 1)
    bounds.append(total)
    # Do not let long uncut takes hide their interior frames.
    for a, b in itertools.pairwise(bounds):
        if b - a < 3:
            continue
        count = math.ceil((b - a) / (fps * 3))
        for s, e in zip(
            np.linspace(a, b, count + 1, dtype=int)[:-1],
            np.linspace(a, b, count + 1, dtype=int)[1:],
        ):
            middle = int((s + e - 1) // 2)
            if np.median(levels[s:e]) < 5:
                continue
            shots.append(
                {"src": sid, "first": int(s), "last": int(e - 1), "mid": middle}
            )
    cap = capture(path)
    page = []
    batch = 0
    try:
        by_mid = {s["mid"]: s for s in shots}
        for i in range(total):
            if not cap.grab():
                break
            if i not in by_mid:
                continue
            ok, pic = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot read frame {i}")
            s = by_mid[i]
            page.append((thumb(pic), f"{sid}   {s['first']} - {s['last']}    @{i}"))
            if len(page) == 24:
                sheet(page, out / f"{sid}-{batch:03}.jpg")
                page = []
                batch += 1
        sheet(page, out / f"{sid}-{batch:03}.jpg")
    finally:
        cap.release()
    return {"fps": round(fps, 7), "frames": total, "shots": shots}


def accents(peaks, seconds, spacing):
    starts = [0.0]
    while seconds - starts[-1] > 1.45 * spacing:
        target = starts[-1] + spacing
        candidates = [
            p
            for p in peaks
            if target - 0.30 * spacing <= p["t"] <= target + 0.5 * spacing
            and seconds - p["t"] > 0.18
        ]
        if candidates:
            target = max(
                candidates,
                key=lambda p: (
                    p["strength"] + 0.45 * p["bass"] - abs(p["t"] - target) / spacing
                ),
            )["t"]
        starts.append(round(target, 5))
    return starts


def rough(peaks, seconds, inputs, spacing):
    starts = accents(peaks, seconds, spacing)
    groups = [v["shots"] for v in inputs.values()]
    eligible = [
        shot
        for i in range(max(map(len, groups)))
        for group in groups
        if i < len(group)
        for shot in [group[i]]
        if shot["last"] - shot["first"] >= 3
    ]
    if not eligible:
        raise ValueError("No visible shots. Check the media or supply a longer take.")
    clips = []
    for i, t in enumerate(starts):
        row = eligible[i % len(eligible)]
        end = starts[i + 1] if i + 1 < len(starts) else seconds
        n = min(
            row["last"] - row["first"],
            max(1, round(inputs[row["src"]]["fps"] * (end - t)) - 1),
        )
        a = max(row["first"], row["mid"] - n // 2)
        clips.append(
            {
                "at": t,
                "src": row["src"],
                "first": a,
                "last": a + n,
                "center": [0.5, 0.5],
                "zoom": [1.09, 1.015] if i % 2 else [1.0, 1.06],
                "effect": "push" if i % 4 == 0 else "cut",
            }
        )
    return clips
