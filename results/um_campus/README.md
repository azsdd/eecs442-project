# Real U-M campus photos: rating and further tests (2026-12-05)

This folder rates the released models on real photos taken on the U-M campus. Every model fails on the campus items
that RealWaste's item table has no class for (0 to 8% on 8 photos: a napkin, paper towels, compostable plates and a
paper cup). On the other 14 photos, 12 of which are recyclables, the models score 81 to 100%. Overall accuracy is 52
to 64%, close to the 55% that always answering "recycling" would score on this mix.

![Every scored photo and each model's verdict](../figures/fig_um_campus_photos.png)

## Test set

The photos are the 42 images in `data/um_campus_photos/`, added on 2026-12-05 (PRs #3 and #4). Each photo has one
row in `data/campus/um_photos_review.csv`, with what it shows, its bin and the rule evidence behind the bin.
`src/make_um_manifest.py` checks that file and writes the manifest `data/campus/um_photos_manifest.csv`.

| Group | Photos | What they are |
| --- | --- | --- |
| Scored single items | 22 | 12 recycling, 8 compost, 2 landfill; 17 close-ups and 5 hard shots (far away, blurred, or inside a bin) |
| No item to sort | 19 | 5 bins and sorting stations, 8 campus scenes, 3 posted signs, 3 geese or a squirrel |
| Excluded | 1 | A paper straw wrapper (um_05): the signs do not settle its bin |

Four objects were photographed more than once (a gallon jug twice, a white card three times, a brown paper towel
twice, a lined bin of paper towels twice), so the 22 scored photos show 17 distinct objects.

**Labels.** Claude made the labels on 2026-12-05 as a first review, from the photos themselves. Two kinds of rule
evidence were used:

- The Planet Blue signs on the sorting stations at Pierpont Commons and Fireside Cafe (photos um_06 to um_08) list:
  - Recycling: paper, cardboard, plastic containers and metal.
  - Landfill: wrappers, straws and lids, plastic bags, paper cups and foam.
  - Compost: food waste, compostable ware, coffee grounds and filters, and napkins.
- The OCSI composting page covers paper towels and plant material.

**No team member has checked these labels yet.** The proposal's two-reviewer check is still to do.

## Results

The trained models report the mean over three seeds. CLIP is one zero-shot run. The rating itself comes from
`src/eval_external.py` (written to `metrics.csv` and `predictions.csv`). The other tests come from
`src/eval_um_photos.py` (written to `breakdown.csv`, `abstention.csv`, `consistency.csv`, `shift.csv` and
`campus_classes.csv`).

| Model | Accuracy (22) | Macro-F1 | Recycling recall (12) | Compost recall (8) | Landfill recall (2) |
| --- | --- | --- | --- | --- | --- |
| DeiT-Tiny 3-way (main model) | 53.0% ± 2.6 | 0.30 | 88.9% | 12.5% | 0% |
| DeiT-Tiny item head + rule table | 56.1% ± 2.6 | 0.40 | 88.9% | 12.5% | 33.3% |
| DINOv2-S 3-way | 63.6% ± 0.0 | 0.53 | 100% | 12.5% | 50% |
| DINOv2-S item head + leftovers (Section 8.9 of the report) | 51.5% ± 2.6 | 0.33 | 86.1% | 0% | 50% |
| CLIP ViT-L/14 zero-shot + rule table | 63.6% | 0.46 | 100% | 12.5% | 50% |
| Always "recycling" (reference) | 54.5% | 0.24 | 100% | 0% | 0% |

The other DINOv2-S item heads in `metrics.csv` score 50.0 to 60.6%.

![Accuracy by item category](../figures/fig_um_campus_categories.png)

**Items with and without a class.** RealWaste's ten item classes do not include a napkin, a paper towel, compostable
ware or a paper cup, and every model fails on exactly those photos:

| Model | 14 photos of items with a class | 8 photos of items with no class |
| --- | --- | --- |
| DeiT-Tiny 3-way (main model) | 83.3% | 0% |
| DeiT-Tiny item head + rule table | 83.3% | 8.3% |
| DINOv2-S 3-way | 100% | 0% |
| DINOv2-S item head + leftovers | 81.0% | 0% |
| CLIP ViT-L/14 zero-shot + rule table | 100% | 0% |
| Always "recycling" (reference) | 85.7% | 0% |

The 14 photos with a class are mostly recyclables, so the first column says little on its own. The second column is
the finding. The item heads show where those photos go:

- **Napkin and paper towels.** The DeiT-Tiny head calls them Paper, so they go to recycling. CLIP calls the napkin
  and the crumpled brown towels Plastic (film), so they go to landfill.
- **Compostable plates.** Every item head calls both BPI plates Plastic (rigid), so they go to recycling.
- **Paper cup.** CLIP calls it Plastic (rigid) and the DINOv2-S item head calls it Metal, so both send it to recycling.

Two errors fall on items that do have a class:

- DeiT-Tiny calls the plastic water bottle Glass, with 0.92 to 0.97 confidence, so it goes to landfill.
- DeiT-Tiny sends the plastic bag to recycling (the item head calls it Paper).

The five hard shots score 40 to 53%, against 55 to 71% for the close-ups.

**Abstention.** This test applies the demo's rule. The temperature and a threshold that keeps 80% of validation
photos are fitted on the validation split; CLIP uses a fixed threshold of 0.6.

| Model | Item photos answered | Accuracy when answered | No-item photos abstained | AUROC, item vs no-item |
| --- | --- | --- | --- | --- |
| DeiT-Tiny 3-way (main model) | 83.3% | 56.4% | 61.4% | 0.83 |
| DeiT-Tiny item head + rule table | 71.2% | 57.7% | 89.5% | 0.90 |
| DINOv2-S 3-way | 78.8% | 67.2% | 80.7% | 0.90 |
| DINOv2-S item head + leftovers | 83.3% | 58.6% | 84.2% | 0.91 |
| CLIP ViT-L/14 zero-shot + rule table | 86.4% | 73.7% | 63.2% | 0.93 |

Confidence flags most photos with no item in them. It does not flag items the model has no class for: the models
still answer 63 to 83% of the 8 no-class photos, and every one of those answers is wrong.

![Confidence on item photos and photos with no item](../figures/fig_um_campus_confidence.png)

**Repeat shots.** For the four objects shot more than once, the trained models give the same bin to every shot in
92 to 100% of (object, seed) pairs. CLIP does so for 3 of the 4 objects. It sends one shot of the lined bin to
landfill and the other to recycling.

**Rotation, brightness and EXIF orientation.** These tests use the 22 scored photos:

- Turning the photos 90 degrees either way or 180 degrees changes 3 of 22 bins or fewer (13.6%, mean over seeds).
- Scaling the brightness by 0.5 or 1.5 changes 2 of 22 bins or fewer.
- CLIP gives the same bin at every rotation.

Phone photos are stored sideways with an EXIF orientation tag. Before this revision, `src/predict.py` ignored that tag
(the Gradio demo already applied it). On the 35 raw phone originals, the old path gave a different bin from the fixed
path on:

- 10 to 12 photos for the three DeiT-Tiny seeds;
- 6 photos for DINOv2-S.

Accuracy on the 20 scored originals moved by at most one photo either way. `predict.py` now applies the tag.

**Three campus item classes (post hoc).** CLIP's item table can grow without training. This test adds three classes,
each with its own prompts and bin rule: "Napkin or paper towel" (compost), "Compostable ware" (compost) and
"Paper cup" (landfill).

| Test set | 10 RealWaste item classes | + 3 campus item classes |
| --- | --- | --- |
| U-M campus photos (22) | 63.6% (macro-F1 0.46) | 77.3% (0.74) |
| RealWaste test (100) | 86.0% (0.86) | 81.0% (0.81) |
| Proxy new-photo test (142) | 94.4% (0.95) | 92.3% (0.92) |

On the campus photos:

- Six photos are fixed: the napkin, both brown towels, both plates and the paper cup. Compost recall rises from 12.5%
  to 75%.
- The three white-card photos break: CLIP now calls them napkins.

On RealWaste, 2 images are fixed and 7 break. The broken ones are a paper item, plastics, miscellaneous trash and a
textile that CLIP now calls a paper cup, napkins or compostable ware. On the proxy set, 3 images break.

The prompts were written after the campus photos had been seen, so 77% is an optimistic estimate.
`campus_classes_changes.csv` lists every image whose bin changed.

## Reproduction and environment checks

```bash
python -I src/make_um_manifest.py
python -I src/eval_external.py --manifest data/campus/um_photos_manifest.csv --out results/um_campus --models deit_direct deit_twostage dinov2 dino_items dino_film dino_public dino_balanced dino_compost dino_food clip_vitl14
python -I src/eval_um_photos.py          # breakdown, abstention, consistency, shift, campus classes
python -I src/figures_um_campus.py       # results/figures/fig_um_campus_*.png
python -I src/check_env.py               # installed versions vs requirements.txt
python -I src/smoke_test_demo.py         # starts the Gradio demo and sends photos through each engine
```

The models in `results/runs/` are the ones on GitHub `main` (commit 2456e14), byte for byte; the GitHub folder
`data/um_campus_photos/` holds photos only.

| Check | Development env (`.venv`, GPU) | Fresh env from `requirements.txt` (CPU) |
| --- | --- | --- |
| Versions vs `requirements.txt` | 3 outside spec: timm 1.0.31 (pin 1.0.15), huggingface_hub 2.4.0 (<1), gradio 6.32 (<6) | all in spec; torch 2.14.1+cpu |
| `pip check` | no conflicts | open-clip-torch 4.2.2 requires timm>=1.0.30 (the optional package conflicts with the pin) |
| Campus rating, 616 predictions (28 checkpoints x 22 photos) | reference | 616 of 616 bins identical; 615 of 616 items (one near-tie on the napkin, same bin); max probability difference 0.004 |
| Demo smoke test (4 engines x 3 photos) | passes (gradio 6.32) | passes (gradio 5.50) |

open-clip-torch 3 and later no longer turns on QuickGELU for OpenAI's CLIP weights, which were trained with it. The
2026-11-16 zero-shot results were computed without it. `src/clip_zeroshot.py` now forces it, and the CLIP results in
`results/` and the report were regenerated. The timm backbone `vit_base_patch32_clip_224.openai` has the same mismatch.
Rerun with QuickGELU (`--backbone clip_b32_quickgelu`), it scores within about 2 points of the published runs
(`results/extensions_summary.md`).

## Caveats

- 22 scored photos, of which 2 are landfill: one photo moves landfill recall by 50 points, and a 95% interval on overall
  accuracy is about ±20 points.
- One reviewer (Claude) made the labels; nobody has checked them yet.
- Several photos repeat the same object, so the unique-object accuracy is in `breakdown.csv` as well.
- The campus-class prompts are post hoc, as noted above.
