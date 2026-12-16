"""Small tests using generated picture and sound. No downloads."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "beat-edit" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import beat_edit as edit
import media


class Timeline(unittest.TestCase):
    def test_onsets(self):
        y = np.zeros(media.RATE * 2, "f")
        for s in (0.31, 0.75, 1.15, 1.60):
            i = round(s * media.RATE)
            y[i : i + 480] = np.hanning(480)
        ts = [p["t"] for p in media.analyze(y)]
        for t in (0.31, 0.75, 1.15, 1.60):
            self.assertLess(min(abs(x - t) for x in ts), 0.025)

    def test_initial_attack_and_clean_edges(self):
        time = np.arange(media.RATE * 2) / media.RATE
        a = np.sin(2 * np.pi * 440 * time) * np.exp(-14 * (time % 0.5))
        positions = [round(p["t"] * 60) for p in media.analyze(a.astype("f"))]
        self.assertEqual(positions, [0, 30, 60, 90])

    def test_silence(self):
        self.assertEqual(media.analyze(np.zeros(media.RATE)), [])
        self.assertEqual(media.accents([], 1.1, 0.5), [0, 0.5])

    def test_frame_collision(self):
        shot = {"src": "v", "first": 0, "last": 4, "at": 0}
        plan = {
            "size": [360, 640],
            "fps": 30,
            "clips": [shot, {**shot, "at": 0.015}],
            "sources": {"v": "video.mp4"},
        }
        with self.assertRaisesRegex(ValueError, "overlapping"):
            edit.validate(plan, 2)

    def test_moving_crop(self):
        img = np.zeros((80, 200, 3), "u1")
        img[:, 100:, :] = 255
        self.assertEqual(edit.crop(img, 90, 160, 0.02, 0.5, 1).max(), 0)
        self.assertEqual(edit.crop(img, 90, 160, 0.98, 0.5, 1).min(), 255)

    def test_monotonic_frame_selection(self):
        c = {
            "first": 409,
            "last": 426,
            "center": [0.1, 0.5],
            "end_center": [0.9, 0.5],
            "zoom": [1.0, 1.4],
        }
        points = [edit.camera(c, i, 24) for i in range(24)]
        self.assertEqual(points[0][0], 409)
        self.assertEqual(points[-1][0], 426)
        self.assertEqual(points, sorted(points))

    def test_preserve_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = Path(d) / "edit.mp4"
            sentinel.write_bytes(b"old file")
            with self.assertRaisesRegex(ValueError, "empty output"):
                edit.fresh(d)
            self.assertEqual(sentinel.read_bytes(), b"old file")


class Workflow(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)

            def run(*args):
                subprocess.run(list(args), cwd=path, check=True, capture_output=True)

            run(
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x180:d=2:r=25",
                "-c:v",
                "libx264",
                "clip 1.mp4",
            )
            run(
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.25:sample_rate=44100",
                "sound.wav",
            )
            script = SCRIPTS / "beat_edit.py"
            run(
                sys.executable,
                script,
                "prepare",
                "sound.wav",
                "clip 1.mp4",
                "--out",
                "scan",
            )
            plan = path / "scan/plan.json"
            data = json.loads(plan.read_text())
            data.update(size=[180, 320], fps=30)
            self.assertGreater(len(data["clips"]), 1)
            data["clips"][-1]["effect"] = "split"
            plan.write_text(json.dumps(data))
            run(sys.executable, script, "proof", "scan/plan.json", "--out", "review")
            self.assertTrue((path / "review/proof-000.jpg").is_file())
            run(sys.executable, script, "render", "scan/plan.json", "--out", "output")
            result = json.loads((path / "output/check.json").read_text())
            self.assertEqual(result["size"], [180, 320])
            self.assertEqual(result["frames"], 38)
            self.assertGreater(result["audio_correlation"], 0.98)
            self.assertTrue((path / "output/cover.jpg").is_file())
            self.assertGreater((path / "output/edit.mp4").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
