"""Bundle only runtime files, even if a local working directory contains media."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "SKILL.md",
    "agents/openai.yaml",
    "references/editing.md",
    "scripts/beat_edit.py",
    "scripts/media.py",
    "scripts/requirements.txt",
)


def build():
    root = Path(__file__).resolve().parent
    skill = root / "skills" / "beat-edit"
    target = root / "dist" / "beat-edit.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w") as archive:
        for name in FILES:
            path = skill / name
            if not path.resolve().is_relative_to(skill):
                raise ValueError(f"Outside skill: {name}")
            entry = ZipInfo(f"beat-edit/{name}", date_time=(2020, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt package")
    return target


if __name__ == "__main__":
    print(build())
