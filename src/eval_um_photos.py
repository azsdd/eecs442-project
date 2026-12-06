"""Further tests on the real U-M campus photos in data/um_campus_photos/.

  python -I src/eval_um_photos.py [--device cuda] [--out results/um_campus]

The bin-accuracy rating itself is eval_external.py on data/campus/um_photos_manifest.csv (metrics.csv and
predictions.csv in the same folder). This script runs the released checkpoints (three seeds each) and CLIP
ViT-L/14 zero-shot on every photo listed in data/campus/um_photos_review.csv and writes to --out:

  breakdown.csv       accuracy by item category (recyclables, compostable paper, plant material, landfill items),
                      by subset (close-up, hard) and per unique object (repeat shots averaged first)
  abstention.csv      the demo's abstention rule (temperature and 80%-coverage threshold from the validation split;
                      a fixed 0.6 for CLIP): coverage and accuracy on the item photos, abstention rate on the photos
                      with no item, and how well calibrated confidence separates the two (AUROC)
  consistency.csv     repeat shots of one object: share of (object, seed) pairs where every shot gets the same bin
  shift.csv           accuracy with each photo turned 90 degrees either way or 180 degrees (what predict.py fed the
                      model for phone photos before it applied EXIF orientation) and with brightness x0.5 and x1.5
  campus_classes.csv  CLIP ViT-L/14 with three campus item classes added to the rule table (napkin or paper towel,
                      compostable ware, paper cup), on the campus photos and the RealWaste and proxy test sets.
                      Post hoc: the prompts were written after the campus photos had been seen.
  photo_predictions.csv  one row per photo, model, seed and shift
  summary.json        everything above in one file
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps

from common import BINS, BIN_TO_IDX, FINE_CLASSES, FINE_TO_BIN, RESULTS, REVIEWED, ROOT, RUNS, read_csv
from predict import calibrate_from_val, load_model
from train import build_transforms, metrics, model_norm, pil_to_tensor256, to_bin_probs

MODELS = {  # key: (label, run name pattern); the same checkpoints as eval_external.py
    "deit_direct": ("DeiT-Tiny 3-way (main model)", "lastblock_brightrot_f1.0_s{}"),
    "deit_twostage": ("DeiT-Tiny item head + rules", "fine_lastblock_brightrot_f1.0_s{}"),
    "dinov2": ("DINOv2-S 3-way", "dinov2_small_lastblock_brightrot_f1.0_s{}"),
    "dino_food": ("DINOv2-S item head + leftovers", "dinov2_small_fine_food_s{}"),
}
CLIP = "clip_vitl14"
CLIP_LABEL = "CLIP ViT-L/14 zero-shot + rules"
CLIP_THRESHOLD = 0.6  # demo.py's threshold for its CLIP engine (no validation calibration)
SEEDS = (0, 1, 2)

SHIFTS = {
    "none": lambda im: im,
    "rot_90_ccw": lambda im: im.rotate(90, expand=True),  # how EXIF orientation 6 photos are stored (most phones)
    "rot_90_cw": lambda im: im.rotate(-90, expand=True),  # EXIF orientation 8
    "rot_180": lambda im: im.rotate(180),
    "bright_0.5": lambda im: ImageEnhance.Brightness(im).enhance(0.5),
    "bright_1.5": lambda im: ImageEnhance.Brightness(im).enhance(1.5),
}

# Extra CLIP item classes for campus items the 10-class table lacks. Wording follows the Planet Blue signs
# (compost: napkins, compostable ware; landfill: paper cups) and the OCSI composting page (paper towels).
CAMPUS_ITEMS = {
    "Napkin or paper towel": ("compost", ["a napkin", "a paper napkin", "a paper towel", "a used paper towel"]),
    "Compostable ware": ("compost", ["a compostable plate", "a compostable bowl", "compostable cutlery",
                                     "a molded fiber plate"]),
    "Paper cup": ("landfill", ["a paper cup", "a paper coffee cup", "a paper hot cup"]),
}
GROUP_ORDER = ["recyclables", "compostable paper", "plant material", "landfill items"]


def category(row: dict) -> str:
    if row["bin"] == "recycling":
        return "recyclables"
    if row["bin"] == "landfill":
        return "landfill items"
    return "compostable paper" if row["item_type"].endswith("(no class)") else "plant material"


def load_photos(review: list[dict], photo_dir: Path, clip_preprocess):
    """Per shift: uint8 256x256 tensors for the timm models and CLIP input tensors."""
    x256 = {s: [] for s in SHIFTS}
    xclip = {s: [] for s in SHIFTS}
    for r in review:
        with Image.open(photo_dir / r["photo"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        for name, fn in SHIFTS.items():
            if name != "none" and r["scored"] != "yes":
                x256[name].append(None)
                xclip[name].append(None)
                continue
            shifted = fn(im)
            x256[name].append(pil_to_tensor256(shifted))
            xclip[name].append(clip_preprocess(shifted))
    return x256, xclip


@torch.no_grad()
def run_logits(model, xs, device) -> np.ndarray:
    mean, std = model_norm(model)
    _, eval_tf = build_transforms("none", 0.0, 0.0, mean, std)
    idx = [i for i, x in enumerate(xs) if x is not None]
    out = np.full((len(xs), model.num_classes), np.nan)
    for k in range(0, len(idx), 32):
        part = idx[k:k + 32]
        batch = torch.stack([eval_tf(xs[i]) for i in part]).to(device)
        out[part] = model(batch).float().cpu().numpy()
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    """Row softmax; rows of NaN (photos not run under a shift) stay NaN."""
    out = np.full_like(z, np.nan)
    ok = ~np.isnan(z).any(1)
    e = np.exp(z[ok] - z[ok].max(1, keepdims=True))
    out[ok] = e / e.sum(1, keepdims=True)
    return out


@torch.no_grad()
def clip_weights(model, tokenize, prompt_sets, device):
    from clip_zeroshot import TEMPLATES

    ws = []
    for prompts in prompt_sets:
        f = model.encode_text(tokenize([t.format(p) for p in prompts for t in TEMPLATES]).to(device)).float()
        f = torch.nn.functional.normalize(f).mean(0)
        ws.append(f / f.norm())
    return torch.stack(ws)


@torch.no_grad()
def clip_features(model, xs, device) -> torch.Tensor:
    idx = [i for i, x in enumerate(xs) if x is not None]
    feats = torch.full((len(xs), model.visual.output_dim), float("nan"))
    for k in range(0, len(idx), 16):
        part = idx[k:k + 16]
        f = model.encode_image(torch.stack([xs[i] for i in part]).to(device)).float()
        feats[part] = torch.nn.functional.normalize(f).cpu()
    return feats


def bins_from_items(p_item: np.ndarray, item_bins: list[str]) -> np.ndarray:
    out = np.zeros((len(p_item), len(BINS)))
    for k, b in enumerate(item_bins):
        out[:, BIN_TO_IDX[b]] += p_item[:, k]
    return out


def mean_sd(values) -> tuple[float, float]:
    values = [v for v in values if v is not None and not np.isnan(v)]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), (float(statistics.stdev(values)) if len(values) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path, default=ROOT / "data/campus/um_photos_review.csv")
    ap.add_argument("--photos", type=Path, default=ROOT / "data/um_campus_photos")
    ap.add_argument("--out", type=Path, default=RESULTS / "um_campus")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import open_clip

    from clip_zeroshot import ITEM_PROMPTS, create_clip

    review = read_csv(args.review)
    scored = np.array([r["scored"] == "yes" for r in review])
    scene = np.array([r["scene_type"] != "item" for r in review])
    y = np.array([BIN_TO_IDX[r["bin"]] if r["scored"] == "yes" else -1 for r in review])
    cats = np.array([category(r) if r["scored"] == "yes" else "" for r in review])
    subsets = np.array([r["subset"] for r in review])
    groups = np.array([r["object_group"] or r["id"] for r in review])

    clip_model, clip_pre = create_clip("ViT-L-14", "openai", args.device)
    tokenize = open_clip.get_tokenizer("ViT-L-14")
    print("loading photos ...", flush=True)
    x256, xclip = load_photos(review, args.photos, clip_pre)

    # ---- predictions: one entry per (model, seed): dict shift -> (raw bin probs, calibrated bin probs, items)
    preds, labels, thresholds = {}, {}, {}
    for key, (label, pattern) in MODELS.items():
        labels[key] = label
        for seed in SEEDS:
            run = RUNS / pattern.format(seed)
            model, cfg = load_model(run, args.device)
            target = cfg.get("target", "bin")
            temperature, threshold = calibrate_from_val(run, target)
            thresholds[(key, seed)] = (temperature, threshold)
            preds[(key, seed)] = {}
            for shift in SHIFTS:
                z = run_logits(model, x256[shift], args.device)
                raw, cal = softmax(z), softmax(z / temperature)
                items = [FINE_CLASSES[int(np.nanargmax(p))] if target == "fine" and not np.isnan(p).any() else ""
                         for p in raw]
                preds[(key, seed)][shift] = (to_bin_probs(raw, target), to_bin_probs(cal, target), items)
            print(f"{run.name}: T={temperature:.2f} threshold={threshold:.2f}", flush=True)
            del model
    labels[CLIP] = CLIP_LABEL
    thresholds[(CLIP, 0)] = (1.0, CLIP_THRESHOLD)
    base_w = clip_weights(clip_model, tokenize, [ITEM_PROMPTS[c] for c in FINE_CLASSES], args.device).cpu()
    ext_names = [*FINE_CLASSES, *CAMPUS_ITEMS]
    ext_bins = [*(FINE_TO_BIN[c] for c in FINE_CLASSES), *(b for b, _ in CAMPUS_ITEMS.values())]
    ext_w = clip_weights(clip_model, tokenize,
                         [*(ITEM_PROMPTS[c] for c in FINE_CLASSES), *(p for _, p in CAMPUS_ITEMS.values())],
                         args.device).cpu()
    preds[(CLIP, 0)], ext_preds = {}, {}
    for shift in SHIFTS:
        f = clip_features(clip_model, xclip[shift], args.device)
        p_item = torch.softmax(100 * f @ base_w.T, dim=1).numpy()
        pb = bins_from_items(p_item, [FINE_TO_BIN[c] for c in FINE_CLASSES])
        items = [FINE_CLASSES[int(np.nanargmax(p))] if not np.isnan(p).any() else "" for p in p_item]
        preds[(CLIP, 0)][shift] = (pb, pb, items)
        if shift == "none":
            p_ext = torch.softmax(100 * f @ ext_w.T, dim=1).numpy()
            ext_preds = (bins_from_items(p_ext, ext_bins), [ext_names[int(np.nanargmax(p))] for p in p_ext])
    print("CLIP done", flush=True)

    # ---- per-photo table
    rows = []
    for (key, seed), by_shift in preds.items():
        temperature, threshold = thresholds[(key, seed)]
        for shift, (raw, cal, items) in by_shift.items():
            for i, r in enumerate(review):
                if np.isnan(raw[i]).any():
                    continue
                rows.append({"id": r["id"], "photo": r["photo"], "scored": r["scored"], "scene_type": r["scene_type"],
                             "bin": r["bin"], "category": cats[i], "model": key, "seed": seed, "shift": shift,
                             "pred": BINS[int(raw[i].argmax())], "pred_item": items[i],
                             "pred_calibrated": BINS[int(cal[i].argmax())], "confidence": float(cal[i].max()),
                             "threshold": threshold, "abstain": bool(cal[i].max() < threshold),
                             **{f"p_{b}": float(cal[i][k]) for k, b in enumerate(BINS)}})
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "photo_predictions.csv", index=False)

    models = [*MODELS, CLIP]
    seeds_of = {m: (SEEDS if m in MODELS else (0,)) for m in models}
    summary = {"photos": len(review), "scored": int(scored.sum()), "no_item_scenes": int(scene.sum()),
               "bins": {b: int((y == k).sum()) for k, b in enumerate(BINS)}, "labels": labels}

    # ---- 1. breakdown
    breakdown = []
    for m in models:
        accs = {}
        for seed in seeds_of[m]:
            raw = preds[(m, seed)]["none"][0]
            ok = (raw.argmax(1) == y) & scored
            scopes = {"all": scored, "close-up": scored & (subsets == "close-up"), "hard": scored & (subsets == "hard"),
                      **{c: cats == c for c in GROUP_ORDER}}
            for name, mask in scopes.items():
                accs.setdefault(name, []).append(float(ok[mask].mean()))
            per_object = pd.Series(ok[scored].astype(float)).groupby(groups[scored]).mean()
            accs.setdefault("unique objects", []).append(float(per_object.mean()))
            mf = metrics(y[scored], raw.argmax(1)[scored])
            accs.setdefault("macro-F1", []).append(mf["macro_f1"])
        for name, vals in accs.items():
            mu, sd = mean_sd(vals)
            n = {"all": int(scored.sum()), "close-up": int((scored & (subsets == "close-up")).sum()),
                 "hard": int((scored & (subsets == "hard")).sum()), "unique objects": int(len(set(groups[scored]))),
                 "macro-F1": int(scored.sum())}.get(name, int((cats == name).sum()))
            breakdown.append({"model": m, "label": labels[m], "scope": name, "n": n, "mean": mu, "sd": sd,
                              "runs": len(vals)})
    bd = pd.DataFrame(breakdown)
    bd.to_csv(args.out / "breakdown.csv", index=False)
    summary["breakdown"] = breakdown

    # ---- 2. abstention on item photos vs no-item scenes
    from sklearn.metrics import roc_auc_score

    abst = []
    for m in models:
        cov, sel, abst_scene, auroc, conf_item, conf_scene = [], [], [], [], [], []
        for seed in seeds_of[m]:
            cal = preds[(m, seed)]["none"][1]
            thr = thresholds[(m, seed)][1]
            conf = cal.max(1)
            answered = scored & (conf >= thr)
            cov.append(float(answered.sum() / scored.sum()))
            sel.append(float((cal.argmax(1) == y)[answered].mean()) if answered.any() else float("nan"))
            abst_scene.append(float((conf[scene] < thr).mean()))
            mask = scored | scene
            auroc.append(float(roc_auc_score(scored[mask].astype(int), conf[mask])))
            conf_item.append(float(np.median(conf[scored])))
            conf_scene.append(float(np.median(conf[scene])))
        rec = {"model": m, "label": labels[m], "threshold": float(np.mean([thresholds[(m, s)][1] for s in seeds_of[m]]))}
        for name, vals in [("item_coverage", cov), ("item_accuracy_answered", sel), ("scene_abstain_rate", abst_scene),
                           ("auroc_item_vs_scene", auroc), ("median_conf_item", conf_item),
                           ("median_conf_scene", conf_scene)]:
            rec[name], rec[name + "_sd"] = mean_sd(vals)
        abst.append(rec)
    pd.DataFrame(abst).to_csv(args.out / "abstention.csv", index=False)
    summary["abstention"] = abst

    # ---- 3. repeat-shot consistency
    multi = [g for g in pd.Series(groups[scored]).value_counts().index if (groups[scored] == g).sum() > 1]
    cons = []
    for m in models:
        same, same_right = [], []
        for seed in seeds_of[m]:
            raw = preds[(m, seed)]["none"][0].argmax(1)
            for g in multi:
                idx = np.where(scored & (groups == g))[0]
                same.append(len(set(raw[idx])) == 1)
                same_right.append(bool((raw[idx] == y[idx]).all()))
        cons.append({"model": m, "label": labels[m], "objects": ",".join(sorted(multi)),
                     "pairs": len(same), "all_shots_same_bin": float(np.mean(same)),
                     "all_shots_correct": float(np.mean(same_right))})
    pd.DataFrame(cons).to_csv(args.out / "consistency.csv", index=False)
    summary["consistency"] = cons

    # ---- 4. orientation and brightness
    shift_rows = []
    for m in models:
        for shift in SHIFTS:
            acc, flips = [], []
            for seed in seeds_of[m]:
                base = preds[(m, seed)]["none"][0].argmax(1)
                p = preds[(m, seed)][shift][0].argmax(1)
                acc.append(float((p == y)[scored].mean()))
                flips.append(float((p != base)[scored].mean()))
            mu, sd = mean_sd(acc)
            shift_rows.append({"model": m, "label": labels[m], "shift": shift, "accuracy": mu, "accuracy_sd": sd,
                               "changed_vs_upright": float(np.mean(flips))})
    pd.DataFrame(shift_rows).to_csv(args.out / "shift.csv", index=False)
    summary["shift"] = shift_rows

    # ---- 5. CLIP with campus item classes (post hoc), campus photos + the two benchmark test sets
    camp = []
    base_pb = preds[(CLIP, 0)]["none"][0]
    ext_pb, ext_items = ext_preds
    for name, pb in [("10 RealWaste item classes (as released)", base_pb), ("+ 3 campus item classes", ext_pb)]:
        mt = metrics(y[scored], pb.argmax(1)[scored])
        camp.append({"set": "U-M campus photos", "n": int(scored.sum()), "item_table": name,
                     "accuracy": mt["accuracy"], "macro_f1": mt["macro_f1"],
                     **{f"recall_{b}": mt["per_class_recall"][b] for b in BINS}})
    changes = [{"set": "U-M campus photos", "id": r["id"], "orig_class": r["item"], "true": r["bin"],
                "pred_released": BINS[int(base_pb[i].argmax())], "pred_campus_classes": BINS[int(ext_pb[i].argmax())],
                "item_released": preds[(CLIP, 0)]["none"][2][i], "item_campus_classes": ext_items[i]}
               for i, r in enumerate(review) if r["scored"] == "yes" and base_pb[i].argmax() != ext_pb[i].argmax()]
    splits = read_csv(REVIEWED / "splits.csv")
    for split, set_name in [("test", "RealWaste test"), ("ood_test", "Proxy new-photo test")]:
        rs = [r for r in splits if r["split"] == split]
        ys = np.array([BIN_TO_IDX[r["bin"]] for r in rs])
        xs = []
        for r in rs:
            with Image.open(ROOT / r["file"]) as im:
                xs.append(clip_pre(im.convert("RGB")))
        f = clip_features(clip_model, xs, args.device)
        bench = {}
        for name, w, names, item_bins in [
                ("10 RealWaste item classes (as released)", base_w, FINE_CLASSES, [FINE_TO_BIN[c] for c in FINE_CLASSES]),
                ("+ 3 campus item classes", ext_w, ext_names, ext_bins)]:
            p_item = torch.softmax(100 * f @ w.T, dim=1).numpy()
            pb = bins_from_items(p_item, item_bins)
            bench[name] = (pb.argmax(1), [names[int(k)] for k in p_item.argmax(1)])
            mt = metrics(ys, pb.argmax(1))
            camp.append({"set": set_name, "n": len(rs), "item_table": name, "accuracy": mt["accuracy"],
                         "macro_f1": mt["macro_f1"], **{f"recall_{b}": mt["per_class_recall"][b] for b in BINS}})
        (b_pred, b_item), (e_pred, e_item) = bench.values()
        changes += [{"set": set_name, "id": r["cid"], "orig_class": r["orig_class"], "true": r["bin"],
                     "pred_released": BINS[b_pred[i]], "pred_campus_classes": BINS[e_pred[i]],
                     "item_released": b_item[i], "item_campus_classes": e_item[i]}
                    for i, r in enumerate(rs) if b_pred[i] != e_pred[i]]
    pd.DataFrame(camp).to_csv(args.out / "campus_classes.csv", index=False)
    pd.DataFrame(changes).to_csv(args.out / "campus_classes_changes.csv", index=False)
    summary["campus_classes"] = camp
    summary["campus_classes_items"] = {r["id"]: ext_items[i] for i, r in enumerate(review) if r["scored"] == "yes"}
    summary["campus_classes_prompts"] = {k: {"bin": b, "prompts": p} for k, (b, p) in CAMPUS_ITEMS.items()}

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        piv = bd.pivot(index="label", columns="scope", values="mean")
        print(piv[["all", "unique objects", "close-up", "hard", *GROUP_ORDER, "macro-F1"]].round(3).to_string())
        print(pd.DataFrame(abst)[["label", "item_coverage", "item_accuracy_answered", "scene_abstain_rate",
                                  "auroc_item_vs_scene"]].round(3).to_string(index=False))
        print(pd.DataFrame(cons)[["label", "all_shots_same_bin", "all_shots_correct"]].round(3).to_string(index=False))
        print(pd.DataFrame(shift_rows).pivot(index="label", columns="shift", values="accuracy")[list(SHIFTS)]
              .round(3).to_string())
        print(pd.DataFrame(camp)[["set", "item_table", "accuracy", "macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
