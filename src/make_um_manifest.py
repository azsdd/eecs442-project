"""Build the eval_external.py manifest for the real campus photos in data/um_campus_photos/.

  python -I src/make_um_manifest.py
  python -I src/eval_external.py --manifest data/campus/um_photos_manifest.csv --out results/um_campus --models ...

data/campus/um_photos_review.csv has one row per photo in data/um_campus_photos/ (a check fails if a photo is
missing or listed twice). Rows with scored=yes need a U-M bin, an item_type and a subset (close-up | hard); the
bin is a human decision and is never guessed here. item_type is one of common.FINE_CLASSES, or a free-text type
ending in "(no class)" for items the 10-class item table has no class for (napkins, paper towels, compostable
plates, paper cups). Output columns: id, file, source (= subset), item_type, bin, item, object_group, sha256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BINS, FINE_CLASSES, ROOT

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
SUBSETS = ("close-up", "hard")


def read_review(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        need = {"id", "photo", "scored", "item_type", "bin", "subset"}
        if not need.issubset(reader.fieldnames or []):
            raise SystemExit(f"{path} must have columns: {', '.join(sorted(need))}")
        return list(reader)


def check_review(rows: list[dict], photo_dir: Path) -> None:
    on_disk = sorted(p.name for p in photo_dir.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    listed = Counter(r["photo"] for r in rows)
    errors = [f"listed twice: {p}" for p, n in listed.items() if n > 1]
    errors += [f"not reviewed: {p}" for p in on_disk if p not in listed]
    errors += [f"listed but missing: {p}" for p in listed if p not in on_disk]
    for line, r in enumerate(rows, start=2):
        if r["scored"] not in ("yes", "no"):
            errors.append(f"line {line}: scored must be yes or no")
        elif r["scored"] == "yes":
            if r["bin"] not in BINS:
                errors.append(f"line {line}: bin must be one of {BINS}")
            if r["subset"] not in SUBSETS:
                errors.append(f"line {line}: subset must be one of {SUBSETS}")
            t = r["item_type"]
            if t not in FINE_CLASSES and not t.endswith("(no class)"):
                errors.append(f"line {line}: item_type {t!r} is not a FINE_CLASSES name or '... (no class)'")
    if len({r["id"] for r in rows}) != len(rows):
        errors.append("ids are not unique")
    if errors:
        raise SystemExit("review file problems:\n  " + "\n  ".join(errors))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path, default=ROOT / "data/campus/um_photos_review.csv")
    ap.add_argument("--photos", type=Path, default=ROOT / "data/um_campus_photos")
    ap.add_argument("--out", type=Path, default=ROOT / "data/campus/um_photos_manifest.csv")
    args = ap.parse_args()

    rows = read_review(args.review)
    check_review(rows, args.photos)
    manifest = []
    for r in rows:
        if r["scored"] != "yes":
            continue
        photo = args.photos / r["photo"]
        manifest.append({
            "id": r["id"],
            # eval_external.py resolves file relative to the manifest's folder
            "file": Path(os.path.relpath(photo.resolve(), args.out.parent.resolve())).as_posix(),
            "source": r["subset"], "item_type": r["item_type"], "bin": r["bin"],
            "item": r.get("item", ""), "object_group": r.get("object_group", ""),
            "sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
        })
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    scenes = Counter(r["scene_type"] for r in rows if r["scored"] == "no")
    print(f"{len(rows)} photos reviewed: {len(manifest)} scored, {len(rows) - len(manifest)} not scored {dict(scenes)}")
    print(f"scored by bin {dict(Counter(m['bin'] for m in manifest))}, by subset {dict(Counter(m['source'] for m in manifest))}")
    print(f"manifest: {args.out}")


if __name__ == "__main__":
    main()
