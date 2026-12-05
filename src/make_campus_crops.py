"""Build an item-level campus test manifest for eval_external.py from campus photos.

The photos in data/campus/images/ mostly show bins and dumpsters, not single items. This script turns the
items you can see in them (or new close-up photos placed in the same folder) into labeled test images.

  python -I src/make_campus_crops.py --requests data/campus/crop_requests.csv
  python -I src/eval_external.py --manifest data/campus/items/manifest.csv \
      --models deit_direct deit_twostage --out results/campus

crop_requests.csv columns (header required):
  scene_id   image stem in --images-dir, e.g. campus_04
  x0,y0,x1,y1  crop box in pixels of the original photo; leave all four empty to use the whole photo
  item_type  one of the ten classes in common.FINE_CLASSES (e.g. "Paper", "Plastic (film)")
  bin        recycling | compost | landfill, the U-M bin YOU decided for this item
  source_label  optional free text (what the item is)

The bin label is a human decision and is never guessed here. Output: <out-dir>/images/<id>.jpg and
<out-dir>/manifest.csv with the columns eval_external.py requires.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageOps

from common import BINS, FINE_CLASSES, ROOT

MIN_SIDE = 64      # refuse crops smaller than this
WARN_SIDE = 224    # the model input size; smaller crops are upscaled


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_requests(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        need = {"scene_id", "x0", "y0", "x1", "y1", "item_type", "bin"}
        if not need.issubset(reader.fieldnames or []):
            raise SystemExit(f"{path} must have columns: {', '.join(sorted(need))}")
        return list(reader)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=Path, default=ROOT / "data/campus/crop_requests.csv")
    ap.add_argument("--images-dir", type=Path, default=ROOT / "data/campus/images")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/campus/items")
    args = ap.parse_args()

    rows = read_requests(args.requests)
    if not rows:
        raise SystemExit("No rows in the requests file.")
    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    manifest = []
    for line, row in enumerate(rows, start=2):
        scene = row["scene_id"].strip()
        if row["bin"] not in BINS:
            raise SystemExit(f"line {line}: bin must be one of {BINS}, got {row['bin']!r}")
        if row["item_type"] not in FINE_CLASSES:
            raise SystemExit(f"line {line}: item_type must be one of {FINE_CLASSES}, got {row['item_type']!r}")
        src = args.images_dir / f"{scene}.jpg"
        if not src.is_file():
            raise SystemExit(f"line {line}: {src} not found")
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        coords = [row[k].strip() for k in ("x0", "y0", "x1", "y1")]
        if any(coords) and not all(coords):
            raise SystemExit(f"line {line}: give all four of x0,y0,x1,y1 or none")
        box = tuple(int(c) for c in coords) if all(coords) else (0, 0, w, h)
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise SystemExit(f"line {line}: crop {box} is outside the {w}x{h} photo")
        if min(x1 - x0, y1 - y0) < MIN_SIDE:
            raise SystemExit(f"line {line}: crop {box} is smaller than {MIN_SIDE}px on a side")
        if min(x1 - x0, y1 - y0) < WARN_SIDE:
            print(f"warning: line {line}: crop is {x1 - x0}x{y1 - y0}px and will be upscaled to 224px")
        counts[scene] = counts.get(scene, 0) + 1
        item_id = f"{scene}_{counts[scene]:02d}"
        out = args.out_dir / "images" / f"{item_id}.jpg"
        im.crop(box).save(out, quality=95)
        manifest.append({
            "id": item_id, "file": f"images/{item_id}.jpg", "source": "campus",
            "item_type": row["item_type"], "bin": row["bin"],
            "source_label": (row.get("source_label") or "").strip(),
            "crop_xyxy": ",".join(map(str, box)),
            "source_sha256": sha256(src), "sha256": sha256(out),
        })
    path = args.out_dir / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    by_bin = {b: sum(m["bin"] == b for m in manifest) for b in BINS}
    print(f"wrote {len(manifest)} crops to {args.out_dir} ({by_bin}); manifest: {path}")


if __name__ == "__main__":
    main()
