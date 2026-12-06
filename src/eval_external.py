"""Evaluate the released checkpoints on a separately labeled external image manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image, ImageOps

from common import BINS, BIN_TO_IDX, FINE_CLASSES, RESULTS, ROOT, RUNS
from predict import load_model, predict_pil
from train import metrics, to_bin_probs

CHECKPOINTS = {
    "deit_direct": "lastblock_brightrot_f1.0_s{}",
    "deit_twostage": "fine_lastblock_brightrot_f1.0_s{}",
    "dinov2": "dinov2_small_lastblock_brightrot_f1.0_s{}",
    "dino_items": "dinov2_small_fine_probe_s{}",
    "dino_film": "dinov2_small_fine_film_s{}",
    "dino_public": "dinov2_small_fine_public_s{}",
    "dino_balanced": "dinov2_small_fine_balanced_s{}",
    "dino_compost": "dinov2_small_fine_compost_s{}",
    "dino_food": "dinov2_small_fine_food_s{}",
}
CLIP = "clip_vitl14"
MODELS = (*CHECKPOINTS, CLIP)
DEFAULT_MODELS = ("deit_direct", "deit_twostage", "dinov2", CLIP)
FIELDS = ("id", "file", "source", "item_type", "bin")
SEEDS = (0, 1, 2)


def read_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must have columns: {', '.join(FIELDS)}")
        rows = list(reader)
    seen_ids, seen_hashes = set(), set()
    if not rows:
        raise ValueError("Manifest has no images.")
    for line, row in enumerate(rows, start=2):
        if any(not (row.get(k) or "").strip() for k in FIELDS):
            raise ValueError(f"Missing required value at manifest line {line}.")
        if row["bin"] not in BIN_TO_IDX or row["id"] in seen_ids:
            raise ValueError(f"Invalid bin or repeated image ID at manifest line {line}.")
        seen_ids.add(row["id"])
        file = (path.parent / row["file"]).resolve()
        with Image.open(file) as image:
            image.verify()
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate image bytes at manifest line {line}: {file.name}")
        if row.get("sha256") and digest != row["sha256"]:
            raise ValueError(f"Image hash differs from the manifest: {file.name}")
        seen_hashes.add(digest)
        row["_path"] = file
    return rows


def read_image(row):
    with Image.open(row["_path"]) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def checkpoint_predictions(rows, checkpoint, device):
    model, cfg = load_model(RUNS / checkpoint, device)
    target = cfg.get("target", "bin")
    result = []
    for row in rows:
        probs, head = predict_pil(model, read_image(row), device=device, target=target)
        item = FINE_CLASSES[head.argmax()] if target == "fine" else ""
        result.append((probs, item))
    return result


def load_clip_vitl14(device, cache):
    """OpenAI CLIP ViT-L/14 and its eval transform.

    open-clip-torch 2.x reads the original JIT checkpoint (through Python, which also supports non-ASCII
    checkpoint paths on Windows). Later releases dropped that loader and the checkpoint URL and serve the same
    weights from the Hugging Face Hub, so they load through clip_zeroshot.create_clip (QuickGELU forced, as in
    the JIT model).
    """
    import open_clip

    from clip_zeroshot import create_clip

    cfg = open_clip.get_pretrained_cfg("ViT-L-14", "openai")
    try:
        from open_clip.model import build_model_from_openai_state_dict
        from open_clip.pretrained import download_pretrained_from_url
        from open_clip.transform import image_transform
    except ImportError:
        build_model_from_openai_state_dict = None
    if build_model_from_openai_state_dict is None or not cfg.get("url"):
        model, preprocess = create_clip("ViT-L-14", "openai", device, cache)
        return model.float(), preprocess
    checkpoint = Path(download_pretrained_from_url(cfg["url"], cache_dir=cache))
    with checkpoint.open("rb") as handle:
        weights = torch.jit.load(handle, map_location="cpu").state_dict()
    model = build_model_from_openai_state_dict(weights).float().eval().to(device)
    preprocess = image_transform(
        model.visual.image_size, is_train=False,
        mean=cfg["mean"], std=cfg["std"],
        interpolation=cfg["interpolation"], resize_mode=cfg["resize_mode"],
    )
    return model, preprocess


@torch.inference_mode()
def clip_predictions(rows, device, cache):
    import open_clip

    from clip_zeroshot import ITEM_PROMPTS, TEMPLATES

    model, preprocess = load_clip_vitl14(device, cache)
    tokenize = open_clip.get_tokenizer("ViT-L-14")
    grouped_prompts = [[tpl.format(p) for p in ITEM_PROMPTS[c] for tpl in TEMPLATES]
                       for c in FINE_CLASSES]
    weights = []
    for prompts in grouped_prompts:
        encoded = model.encode_text(tokenize(prompts).to(device)).float()
        weights.append(torch.nn.functional.normalize(encoded).mean(0))
    weights = torch.nn.functional.normalize(torch.stack(weights))

    result = []
    for start in range(0, len(rows), 8):
        batch = torch.stack([preprocess(read_image(r)) for r in rows[start:start + 8]]).to(device)
        features = torch.nn.functional.normalize(model.encode_image(batch).float())
        head = (100 * features @ weights.T).softmax(dim=1).cpu().numpy()
        for probs, fine in zip(to_bin_probs(head, "fine"), head):
            result.append((probs, FINE_CLASSES[fine.argmax()]))
    return result


def summarize(model, rows, predictions):
    sources = sorted({row["source"] for row in rows})
    result = []
    for scope, source in [("overall", ""), *(("source", name) for name in sources)]:
        indices = [i for i, r in enumerate(rows) if scope == "overall" or r["source"] == source]
        labels = np.array([BIN_TO_IDX[rows[i]["bin"]] for i in indices])
        support = Counter(labels)
        present = [b for b, k in BIN_TO_IDX.items() if support[k]]
        runs = [metrics(labels, np.array([p[i][0].argmax() for i in indices])) for p in predictions]
        accuracy = [m["accuracy"] for m in runs]
        # A source may contain only one or two bins. Average over bins present in that source.
        f1 = [statistics.mean(m["per_class_f1"][b] for b in present) for m in runs]
        result.append({
            "model": model, "scope": scope, "source": source, "n": len(indices), "runs": len(runs),
            **{f"n_{b}": support[BIN_TO_IDX[b]] for b in BINS},
            "accuracy": statistics.mean(accuracy),
            "accuracy_sd": statistics.stdev(accuracy) if len(runs) > 1 else "",
            "macro_f1": statistics.mean(f1),
            "macro_f1_sd": statistics.stdev(f1) if len(runs) > 1 else "",
            **{f"recall_{b}": statistics.mean(m["per_class_recall"][b] for m in runs)
               if b in present else "" for b in BINS},
        })
    return result


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/external/external_test.csv")
    parser.add_argument("--out", type=Path, default=RESULTS / "external")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not repeat a model")
    rows = read_manifest(args.manifest)
    print(json.dumps({"images": len(rows), "bins": Counter(r["bin"] for r in rows),
                      "sources": Counter(r["source"] for r in rows)}), flush=True)
    if args.validate_only:
        return
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    scores, summary = [], []
    for name in args.models:
        if name == CLIP:
            checkpoints = ["ViT-L-14/openai"]
        else:
            checkpoints = [CHECKPOINTS[name].format(seed) for seed in SEEDS]
        runs = []
        for checkpoint in checkpoints:
            print(f"Evaluating {name}: {checkpoint}", flush=True)
            if name == CLIP:
                pred = clip_predictions(rows, args.device, args.clip_cache)
            else:
                pred = checkpoint_predictions(rows, checkpoint, args.device)
            runs.append(pred)
            for row, (probs, item) in zip(rows, pred):
                scores.append({"model": name, "checkpoint": checkpoint, **{k: row[k] for k in FIELDS},
                               "pred": BINS[probs.argmax()], "pred_item": item,
                               **{f"p_{b}": float(p) for b, p in zip(BINS, probs)}})
        stats = summarize(name, rows, runs)
        summary.extend(stats)
        save_csv(args.out / "predictions.csv", scores)
        save_csv(args.out / "metrics.csv", summary)
        print(json.dumps(stats[0]), flush=True)


if __name__ == "__main__":
    main()
