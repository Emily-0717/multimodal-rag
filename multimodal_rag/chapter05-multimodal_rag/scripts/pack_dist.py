"""Pack project into dist/chapter05-multimodal_rag.zip with runtime junk excluded."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
ZIP_PATH = DIST / "chapter05-multimodal_rag.zip"
ROOT_NAME = "chapter05-multimodal_rag"

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "vector_db",
    ".firecrawl",
    "__pycache__",
    "dist",
    "models",
    ".idea",
    ".vscode",
    ".cursor",
}
EXCLUDE_FILES = {".env"}
EXCLUDE_SUFFIXES = {".pyc"}


def should_skip_dir(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDE_DIRS for p in parts):
        return True
    if len(parts) >= 2 and parts[0] == "evaluation" and parts[1] == "results":
        return True
    if len(parts) >= 2 and parts[0] == "data" and parts[1] == "uploads":
        return True
    return False


def main() -> None:
    DIST.mkdir(exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    count = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            p = Path(dirpath)
            rel = p.relative_to(ROOT)
            if should_skip_dir(rel):
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            if rel.parts == ("evaluation",) and "results" in dirnames:
                dirnames.remove("results")

            for name in filenames:
                if name in EXCLUDE_FILES or Path(name).suffix in EXCLUDE_SUFFIXES:
                    continue
                if name == "pack_dist.py" and rel.parts == ("scripts",):
                    # keep the packer script in the zip; useful for rebuilds
                    pass
                fp = p / name
                arc = Path(ROOT_NAME) / fp.relative_to(ROOT)
                zf.write(fp, arc.as_posix())
                count += 1

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"OK: {ZIP_PATH}")
    print(f"Files: {count}")
    print(f"Size: {size_mb:.2f} MB")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        tops = sorted({n.split("/")[0] for n in names})
        print("Top-level:", tops)
        print("Entries:", len(names))


if __name__ == "__main__":
    main()
