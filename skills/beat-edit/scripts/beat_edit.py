"""Beat Edit — inspect footage, review a paper cut, render and verify."""

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from media import (
    RATE,
    analyze,
    capture,
    check_tools,
    file,
    inspect_video,
    rough,
    sheet,
    sound,
    write,
)
from PIL import Image, ImageDraw, ImageFont


def fresh(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose an empty output folder: {path}")
    return path


def prepare(args):
    check_tools()
    if args.spacing < 0.18 or not math.isfinite(args.spacing):
        raise ValueError("spacing must be at least .18 seconds")
    out = fresh(args.out)

    def relative(p):
        try:
            return os.path.relpath(file(p), out)
        except ValueError:
            return str(file(p))

    audio = sound(args.audio)
    seconds = len(audio) / RATE
    peaks = analyze(audio)
    write(out / "onsets.json", peaks)
    inputs = {}
    sources = {}
    for i, p in enumerate(args.clips):
        key = f"v{i + 1}"
        sources[key] = relative(p)
        inputs[key] = inspect_video(p, key, out)
        print(f"{key} — {len(inputs[key]['shots'])} candidates", flush=True)
    write(out / "shots.json", inputs)
    plan = {
        "audio": relative(args.audio),
        "sources": sources,
        "size": [1080, 1920],
        "fps": 60,
        "cover": 0.0,
        "clips": rough(peaks, seconds, inputs, args.spacing),
    }
    write(out / "plan.json", plan)
    print(f"{seconds:.3f}s · {len(peaks)} onsets · draft {out / 'plan.json'}")


def pair(c, name, default, lo, hi):
    v = c.get(name, default)
    if not isinstance(v, list):
        v = [v, v]
    if len(v) != 2 or not all(isinstance(z, (int, float)) and lo <= z <= hi for z in v):
        raise ValueError(f"{name} must be a value or pair in [{lo}, {hi}]")
    return v


def validate(plan, seconds):
    w, h = plan["size"]
    fps = plan["fps"]
    if not all(type(v) is int and 128 <= v <= 4096 and v % 2 == 0 for v in (w, h)):
        raise ValueError("Expected even width and height in 128..4096")
    if type(fps) is not int or not 12 <= fps <= 120:
        raise ValueError("fps must be an integer in 12..120")
    if not 0 <= plan.get("cover", 0) < seconds:
        raise ValueError("cover outside the track")
    if not plan["clips"]:
        raise ValueError("Empty cut list")
    starts = []
    for i, c in enumerate(plan["clips"]):
        if c["src"] not in plan["sources"]:
            raise ValueError(f"Unknown source at cut {i}")
        if not (
            type(c["first"]) is int
            and type(c["last"]) is int
            and 0 <= c["first"] <= c["last"]
        ):
            raise ValueError(f"Invalid frame range at cut {i}")
        if c.get("grade", "film") not in ("film", "steel", "red", "warm", "clean"):
            raise ValueError(f"Unknown grade at cut {i}")
        if c.get("effect", "cut") not in ("push", "cut", "glitch", "split", "whip"):
            raise ValueError(f"Unknown effect at cut {i}")
        if not 0 < c.get("gain", 1) <= 4:
            raise ValueError("gain outside (0, 4]")
        if not 0 <= c.get("text_y", 0.73) <= 1:
            raise ValueError("text_y must be 0..1")
        pair(c, "zoom", 1, 1, 6)
        for key in ("center", "end_center"):
            if not isinstance(c.get(key, [0.5, 0.5]), list):
                raise TypeError("Expected [x,y]")
            pair(c, key, [0.5, 0.5], 0, 1)
        if not 0 <= c["at"] < seconds:
            raise ValueError(f"Cut {i} outside track")
        starts.append(round(c["at"] * fps))
    starts.append(round(seconds * fps))
    if plan["clips"][0]["at"] != 0 or any(
        a >= b for a, b in itertools.pairwise(starts)
    ):
        raise ValueError(
            "Start at 0. Increase times without overlapping output frames."
        )
    return starts


def camera(c, i, count):
    v = i / max(count - 1, 1)
    u = 0.71 * v + 0.29 * (0.5 + 0.5 * (2 * v - 1) ** 3)
    x, y = c.get("center", [0.5, 0.5])
    ex, ey = c.get("end_center", [x, y])
    a, b = pair(c, "zoom", 1, 1, 6)
    z = a + (b - a) * (
        0.32 * v + 0.68 * (1 - (1 - v) ** 3) if b < a else 0.58 * v + 0.42 * v**3
    )
    n = round(c["first"] + u * (c["last"] - c["first"]))
    return n, x + (ex - x) * u, y + (ey - y) * u, z


def crop(pic, w, h, x, y, z):
    ph, pw = pic.shape[:2]
    scale = min(pw / w, ph / h) / z
    cw, ch = min(pw, max(1, round(w * scale))), min(ph, max(1, round(h * scale)))
    x0 = max(0, min(pw - cw, round(x * pw - cw / 2)))
    y0 = max(0, min(ph - ch, round(y * ph - ch / 2)))
    return cv2.resize(
        pic[y0 : y0 + ch, x0 : x0 + cw],
        (w, h),
        interpolation=cv2.INTER_CUBIC if cw < w else cv2.INTER_AREA,
    )


def lut(grade, gain):
    g = np.arange(256, dtype="f") / 255 * gain
    if grade == "clean":
        t = g
    else:
        t = np.where(g <= 0.62, g, 0.62 + 0.39 * (1 - np.exp(-(g - 0.62) * 2.85)))
        t = np.clip((t**0.88 - 0.039) * 1.064, 0, 1)
        t = 0.72 * t + 0.28 * t * t * (3 - 2 * t)
    tint = {
        "film": [0.054, 0.02, -0.054],
        "steel": [0.097, 0.022, -0.072],
        "warm": [-0.064, -0.041, 0.078],
    }.get(grade, [0, 0, 0])
    table = np.stack([t + q * t * (1 - t) * 3.9 for q in tint], axis=-1)
    if grade == "red":
        table = np.stack(
            [0.045 + 0.19 * t**2, 0.018 + 0.16 * t**3, 0.033 + np.minimum(1, t * 1.48)],
            axis=-1,
        )
    return np.uint8(np.clip(table * 255, 0, 255)).reshape(256, 1, 3)


def caption(c, w, h, font_path):
    text = c.get("text", "")
    if not text:
        return None
    if not isinstance(text, str) or len(text) > 120 or "\n" in text:
        raise ValueError("Use short single-line captions")
    font_size = max(14, round(min(w * 0.064, h * 0.078)))
    path = font_path or "DejaVuSansMono-Bold.ttf"
    if not font_path and shutil.which("fc-match"):
        preferred = subprocess.run(
            ["fc-match", "-f", "%{file}", "monospace:lang=ru:weight=bold"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if preferred and Path(preferred).is_file():
            path = preferred
    try:
        font = ImageFont.truetype(path, font_size)
    except OSError as err:
        raise ValueError(
            "Set font in plan.json to a local TrueType font supporting the caption"
        ) from err
    font = font.font_variant(
        size=max(9, int(font_size * min(1, w * 0.82 / max(font.getlength(text), 1))))
    )
    if font.getlength(text) > w * 0.9:
        raise ValueError("Caption too long for output")
    strip = Image.new("RGBA", (w, font_size * 2))
    draw = ImageDraw.Draw(strip)
    draw.text(
        (w // 2, font_size),
        text,
        font=font,
        anchor="mm",
        fill="#fff9eb",
        stroke_width=max(1, w // 470),
        stroke_fill=(3, 6, 9, 220),
    )
    yy = int(min(h - 2 * font_size, max(0, h * c.get("text_y", 0.73) - font_size)))
    rgba = np.asarray(strip, dtype="f")
    return yy, rgba[:, :, 2::-1], rgba[:, :, 3:] / 255


def effect(pic, prior, kind, i, fps):
    f = i * 60 / fps
    if kind == "cut" or f > 8:
        return pic
    h, w = pic.shape[:2]
    pulse = math.exp(-f / 2.5)
    if kind == "whip":
        return cv2.blur(pic, (max(1, int(0.084 * w * pulse)), 1))
    if kind == "push":
        big = crop(pic, w, h, 0.5, 0.5, 1 + 0.083 * pulse)
        return cv2.addWeighted(big, 0.33, pic, 0.67, 0)
    if kind == "split" and prior is not None:
        x = int(w * 0.51 * min(1, max(0, (6 - f) / 4)))
        pic[:, :x] = prior[:, :x]
    rng = np.random.default_rng(i + 103)
    for k in range(10):
        y = int(rng.uniform(0, h))
        s = slice(y, min(h, y + int(h * rng.uniform(0.004, 0.044))))
        block = prior[s] if prior is not None and f < 3 and k % 3 == 0 else pic[s]
        pic[s] = np.roll(block, int(rng.uniform(-0.067, 0.067) * w * pulse), axis=1)
    shift = round(0.011 * w * pulse)
    pic[:, :, 2] = np.roll(pic[:, :, 2], shift, axis=1)
    pic[:, :, 0] = np.roll(pic[:, :, 0], -shift, axis=1)
    return pic


def render_clip(c, src, size, fps, count, prior, font, proof):
    w, h = size
    cap = capture(src)
    try:
        index = -1
        if c["first"] and cap.set(cv2.CAP_PROP_POS_FRAMES, c["first"]):
            index = round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if index >= c["first"]:
            raise ValueError(
                "Inaccurate frame seek. Transcode to constant frame rate first."
            )
        label = caption(c, w, h, font)
        grade = c.get("grade", "film")
        table = lut(grade, c.get("gain", 1))
        frames = range(count) if not proof else [0, count // 2, count - 1]
        source = None
        for i in frames:
            n, x, y, z = camera(c, i, count)
            if index < n:
                while index < n:
                    if not cap.grab():
                        raise ValueError(f"Frame {n} outside {src.name}")
                    index += 1
                ok, source = cap.retrieve()
                if not ok:
                    raise ValueError(f"Failed to decode {src.name} at {n}")
            frame = crop(source, w, h, x, y, z)
            if grade in ("steel", "red", "film"):
                gray = cv2.cvtColor(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
                )
                saturation = {"film": 0.76, "steel": 0.11, "red": 0}[grade]
                frame = cv2.addWeighted(frame, saturation, gray, 1.0 - saturation, 0)
            frame = cv2.LUT(frame, table)
            if grade != "clean":
                frame = cv2.addWeighted(
                    frame, 1.23, cv2.GaussianBlur(frame, (5, 5), 1.25), -0.23, 0
                )
            frame = effect(frame, prior, c.get("effect", "cut"), i, fps)
            if label:
                top, rgb, alpha = label
                strip = frame[top : top + len(rgb)]
                strip[:] = np.uint8(strip * (1 - alpha) + rgb * alpha)
            yield frame
    finally:
        cap.release()


def check(path, audio, expected, size, fps):
    meta = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    track = next(s for s in meta["streams"] if s["codec_type"] == "audio")
    if [video["width"], video["height"]] != list(size):
        raise ValueError("Unexpected output size")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "scale=36:64",
            "-pix_fmt",
            "gray",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    images = np.frombuffer(raw, "u1").reshape(-1, 64, 36)
    if len(images) != expected:
        raise ValueError(f"Unexpected output length {len(images)}")
    a = sound(path)
    length = min(len(audio), len(a))
    delta = abs(float(video["duration"]) - float(track["duration"]))
    if delta > max(0.04, 1 / fps):
        raise ValueError("Audio and video durations differ")
    denominator = float(np.linalg.norm(audio[:length])) * np.linalg.norm(a[:length])
    corr = (
        float(np.dot(audio[:length], a[:length]) / denominator)
        if denominator > 1e-8
        else None
    )
    if corr is not None and corr < 0.9:
        raise ValueError(f"Check audio alignment (correlation {corr:.3f})")
    return {
        "frames": len(images),
        "fps": fps,
        "size": size,
        "duration_s": float(video["duration"]),
        "audio_delta_ms": round(delta * 1000, 3),
        "audio_correlation": corr,
        "near_black_frames": int((images.mean((1, 2)) < 5).sum()),
        "loop_difference": round(
            float(np.abs(images[0].astype("i2") - images[-1]).mean()), 2
        ),
    }


def edit(args):
    check_tools()
    path = file(args.plan)
    plan = json.loads(path.read_text(encoding="utf-8-sig"))
    audio = file(path.parent / plan["audio"])
    sources = {k: file(path.parent / v) for k, v in plan["sources"].items()}
    font = str(file(path.parent / plan["font"])) if plan.get("font") else None
    ref = sound(audio)
    starts = validate(plan, len(ref) / RATE)
    fps = plan["fps"]
    w, h = plan["size"]
    proof = args.command == "proof"
    if proof:
        w, h = round(w * 320 / max(w, h)), round(h * 320 / max(w, h))
    out = fresh(args.out)
    poster = min(starts[-1] - 1, round(plan.get("cover", 0) * fps))
    with tempfile.TemporaryDirectory(dir=out) as d:
        tmp = Path(d)
        video = tmp / "edit.mp4"
        proc = None
        if not proof:
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-threads",
                "4",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
                str(video),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        prior = None
        grid = []
        try:
            for j, c in enumerate(plan["clips"]):
                num = starts[j + 1] - starts[j]
                src = sources[c["src"]]
                for i, frame in enumerate(
                    render_clip(c, src, (w, h), fps, num, prior, font, proof)
                ):
                    if proof:
                        grid.append((frame, f"{j + 1} {['in', 'mid', 'out'][i]}"))
                    else:
                        proc.stdin.write(frame.tobytes())
                        if starts[j] + i == poster and not cv2.imwrite(
                            str(tmp / "cover.jpg"), frame, [1, 96]
                        ):
                            raise OSError("Cover export failed")
                prior = frame
                if len(grid) == 18 or (grid and j + 1 == len(plan["clips"])):
                    sheet(grid, tmp / f"proof-{j // 6:03}.jpg", 3)
                    grid = []
            if proc:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Encoding failed")
                report = check(video, ref, starts[-1], [w, h], fps)
                report["shots"] = len(plan["clips"])
                write(tmp / "check.json", report)
                print(report)
        finally:
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait()
        for item in tmp.iterdir():
            item.rename(out / item.name)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser(
        "prepare", help="Scan local clips, measure audio and propose an editable plan."
    )
    prep.add_argument("audio")
    prep.add_argument("clips", nargs="+")
    prep.add_argument(
        "--spacing", type=float, default=0.51, help="Approximate cut spacing in seconds"
    )
    prep.add_argument("--out", required=True)
    for action in ("proof", "render"):
        p = commands.add_parser(
            action, help="Read a plan and write to a new or empty directory."
        )
        p.add_argument("plan")
        p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            edit(args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
        cv2.error,
    ) as error:
        print(f"beat-edit: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
