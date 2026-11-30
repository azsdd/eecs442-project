"""Train DINOv2 item heads and save checkpoints loadable by predict.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn
from torch.nn import functional as F

from common import BINS, FINE_CLASSES, FINE_TO_IDX, REVIEWED, ROOT, RUNS, read_csv, seed_everything, write_csv
from train import FINE_BIN_IDX, build_model, build_transforms, load_image_256, metrics, model_norm, preload, to_bin_probs

BACKBONE = "dinov2_small"
FILM = FINE_TO_IDX["Plastic (film)"]
RIGID = FINE_TO_IDX["Plastic (rigid)"]
VARIANTS = {
    "plain": "dinov2_small_fine_probe",
    "film": "dinov2_small_fine_film",
    "public": "dinov2_small_fine_public",
    "balanced": "dinov2_small_fine_balanced",
    "compost": "dinov2_small_fine_compost",
    "food": "dinov2_small_fine_food",
}
BALANCED_VARIANTS = {"balanced", "compost", "food"}
SUPPLEMENT_VARIANTS = BALANCED_VARIANTS | {"public"}
EVAL_SPLITS = ("val", "test", "ood_test")
SEEDS = (0, 1, 2)
EPOCHS = 40
HEAD_LR = 1e-2
BATCH_SIZE = 32


@torch.no_grad()
def encode(model, images, transform, device):
    features = []
    for batch in images.split(16):
        inputs = torch.stack([transform(image) for image in batch]).to(device)
        features.append(model.forward_head(model.forward_features(inputs), pre_logits=True).cpu())
    return torch.cat(features)


@torch.no_grad()
def evaluate(head, features, labels):
    head_probs = head(features).softmax(dim=1).numpy()
    item_truth = labels.numpy()
    bin_probs = to_bin_probs(head_probs, "fine")
    bin_truth = FINE_BIN_IDX[item_truth]
    bin_pred = bin_probs.argmax(1)
    item_pred = head_probs.argmax(1)
    score = metrics(bin_truth, bin_pred)
    score["fine_accuracy"] = float((item_pred == item_truth).mean())
    for name, index in (("film", FILM), ("rigid", RIGID)):
        subset = item_truth == index
        score[f"{name}_n"] = int(subset.sum())
        score[f"{name}_bin_recall"] = float((bin_pred[subset] == bin_truth[subset]).mean()) if subset.any() else None
        score[f"{name}_item_recall"] = float((item_pred[subset] == index).mean()) if subset.any() else None
    return score, head_probs, bin_probs, item_truth, bin_truth


def train_head(name, seed, features, labels, n_images, evaluation, eval_rows, variant, n_views, device,
               supplement):
    seed_everything(seed)
    head = nn.Linear(features.shape[1], len(FINE_CLASSES))
    counts = labels.bincount(minlength=len(FINE_CLASSES)) // n_views
    weights = torch.ones(len(FINE_CLASSES))
    if variant != "plain":
        weights[FILM] = (counts[RIGID] / counts[FILM].clamp(min=1)).clamp(min=1)
    item_bins = torch.as_tensor(FINE_BIN_IDX)
    compost_items = item_bins == BINS.index("compost")
    if variant in BALANCED_VARIANTS:
        bin_weight = torch.bincount(item_bins, weights=counts * weights, minlength=len(BINS))
        if (bin_weight == 0).any():
            raise ValueError("Bin-balanced training requires samples from every bin.")
        weights *= (bin_weight.mean() / bin_weight)[item_bins]
    compost_weight = counts[~compost_items].sum() / counts[compost_items].sum().clamp(min=1)
    objective = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=0.05)
    n_batches = (len(labels) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * n_batches)
    best_score, best_state, history = -1.0, {}, []
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for indices in torch.randperm(len(labels)).split(BATCH_SIZE):
            target = labels[indices]
            logits = head(features[indices])
            loss = objective(logits, target)
            if variant == "compost":
                compost_odds = logits[:, compost_items].logsumexp(1) - logits[:, ~compost_items].logsumexp(1)
                loss += F.binary_cross_entropy_with_logits(
                    compost_odds, compost_items[target].float(), pos_weight=compost_weight,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(indices)
        validation, *_ = evaluate(head, *evaluation["val"])
        value = validation["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(labels),
                        "val_macro_f1": value, "val_film_bin_recall": validation["film_bin_recall"]})
        if value > best_score:
            best_score, best_epoch = value, epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    result = {
        "name": name,
        "config": {"name": name, "backbone": BACKBONE, "model": "linear", "target": "fine",
                   "extra_splits": ["extra_film"] if variant != "plain" else [],
                   "supplement": str(supplement) if variant in SUPPLEMENT_VARIANTS else None,
                   "film_loss_weight": float(weights[FILM]), "training_views_per_image": n_views,
                   "aug": "clean+brightrot", "seed": seed, "epochs": EPOCHS, "lr_head": HEAD_LR},
        "feature_device": device, "n_train": n_images, "n_trainable_params": sum(p.numel() for p in head.parameters()),
        "train_item_counts": dict(zip(FINE_CLASSES, counts.tolist())),
        "best_epoch": best_epoch, "train_head_s": time.perf_counter() - started,
    }
    if variant in BALANCED_VARIANTS:
        result["config"]["item_loss_weights"] = dict(zip(FINE_CLASSES, weights.tolist()))
        result["config"]["compost_binary_loss"] = variant == "compost"
    for split, (x, y) in evaluation.items():
        score, head_p, bin_p, item_y, bin_y = evaluate(head, x, y)
        result[split] = score
        write_csv(run / f"preds_{split}.csv", [
            {"cid": row["cid"], "orig_class": row["orig_class"], "true": BINS[bin_y[i]],
             "pred": BINS[bin_p[i].argmax()], "fine_true": FINE_CLASSES[item_y[i]],
             "fine_pred": FINE_CLASSES[head_p[i].argmax()],
             **{f"p_{b}": float(p) for b, p in zip(BINS, bin_p[i])},
             **{f"pf_{k}": float(p) for k, p in enumerate(head_p[i])}}
            for i, row in enumerate(eval_rows[split])
        ])
    torch.save({f"head.{k}": v for k, v in best_state.items()}, run / "trainable_state.pt")
    (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{name}: epoch={best_epoch} val_f1={best_score:.3f} "
          f"val_film={result['val']['film_bin_recall']} test_f1={result['test']['macro_f1']:.3f}", flush=True)


def preload_supplement(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError("The supplemental training manifest is empty.")
    test_manifests = (ROOT / "data/external/external_test.csv", ROOT / "data/external_followup/manifest.csv")
    excluded = {r[key] for p in test_manifests if p.exists() for r in read_csv(p)
                for key in ("sha256", "source_sha256")}
    images, labels, seen = [], [], set()
    for row in rows:
        file = path.parent / row["file"]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != row["sha256"] or digest in excluded or row["source_sha256"] in excluded:
            raise ValueError(f"Invalid supplemental hash or external test overlap: {file}")
        if row["source_sha256"] in seen:
            raise ValueError(f"Repeated supplemental source image: {file}")
        seen.add(row["source_sha256"])
        images.append(load_image_256(file))
        labels.append(FINE_TO_IDX[row["item_type"]])
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=("plain", "film"))
    parser.add_argument("--supplement", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if bool(SUPPLEMENT_VARIANTS.intersection(args.variants)) != (args.supplement is not None):
        parser.error("--supplement is required for the public, balanced, compost, and food variants")
    torch.set_num_threads(args.threads)
    seed_everything(0)
    rows = read_csv(REVIEWED / "splits.csv")
    standard_rows = [r for r in rows if r["split"] == "train"]
    train_rows = standard_rows + [r for r in rows if r["split"] == "extra_film"]
    eval_rows = {name: [r for r in rows if r["split"] == name] for name in EVAL_SPLITS}

    model = build_model("linear", BACKBONE, len(FINE_CLASSES)).eval().to(args.device)
    train_transform, eval_transform = build_transforms("brightrot", 45, 0.4, *model_norm(model))
    images, labels = preload(train_rows, "fine")
    views = (eval_transform, train_transform, train_transform)
    features = []
    for index, transform in enumerate(views, start=1):
        print(f"Encoding training view {index}/{len(views)} ({len(train_rows)} images)", flush=True)
        features.append(encode(model, images, transform, args.device))
    del images
    supplemental = []
    if args.supplement:
        supplement_images, supplement_labels = preload_supplement(args.supplement)
        for index, transform in enumerate(views, start=1):
            print(f"Encoding supplemental view {index}/{len(views)} ({len(supplement_labels)} images)", flush=True)
            supplemental.append(encode(model, supplement_images, transform, args.device))
        del supplement_images
    evaluation = {}
    for split, selected in eval_rows.items():
        print(f"Encoding {split} ({len(selected)} images)", flush=True)
        split_images, split_labels = preload(selected, "fine")
        evaluation[split] = (encode(model, split_images, eval_transform, args.device), split_labels)
    for variant in args.variants:
        prefix = VARIANTS[variant]
        n = len(standard_rows) if variant == "plain" else len(train_rows)
        if variant in SUPPLEMENT_VARIANTS:
            x = torch.cat([torch.cat((base, extra)) for base, extra in zip(features, supplemental)])
            y = torch.cat((labels, supplement_labels)).repeat(len(views))
            n += len(supplement_labels)
        else:
            x = torch.cat([view[:n] for view in features])
            y = labels[:n].repeat(len(views))
        for seed in SEEDS:
            train_head(f"{prefix}_s{seed}", seed, x, y, n, evaluation, eval_rows,
                       variant, len(views), args.device, args.supplement)


if __name__ == "__main__":
    main()
