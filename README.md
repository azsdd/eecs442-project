# Campus Waste Sorting with Vision Transformers (EECS 442)

Photo-based classifier for the three U-M campus disposal bins (recycling, compost, and landfill).
The main model is the proposal's pretrained **DeiT-Tiny** with its last transformer block fine-tuned.
Stronger backbones (DINOv2-S, CLIP) are kept as optional extensions beyond the proposal.

## Main model (DeiT-Tiny)

Last-block fine-tuning with brightness + rotation augmentation on all 461 training images, mean of 3 seeds:

| Configuration | RealWaste test acc | RealWaste macro-F1 | Proxy new-photo acc | Proxy macro-F1 |
| --- | --- | --- | --- | --- |
| Linear probe, no aug, 100% (baseline) | 0.760 | 0.758 | 0.716 | 0.725 |
| **Last-block FT, aug, 100% (main model)** | **0.803** | **0.801** | **0.768** | **0.775** |

The full 2 x 2 x 2 grid (linear probe vs last block, augmentation vs none, 25% vs 100% data, 3 seeds) is in
`results/summary.md`. `src/predict.py` and `src/demo.py` use DeiT-Tiny by default.

## Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install -r requirements.txt
# GPU build of PyTorch (optional), e.g.:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

The first run downloads the pretrained DeiT-Tiny weights (`timm/deit_tiny_patch16_224.fb_in1k`) from Hugging Face, so
the machine needs internet access to huggingface.co. Only the trained head and last block are stored in
`results/runs/*/trainable_state.pt`; the frozen backbone comes from the public weights.
Scripts are run in isolated mode (`python -I`) because they read downloaded data.
The optional CLIP comparison also requires `open-clip-torch`.

## Data

- `data/raw/realwaste/realwaste.zip` from https://archive.ics.uci.edu/static/public/908/realwaste.zip (extract to
  `data/raw/realwaste/extracted/`). The 905 images the benchmark uses are already included (see `data/DATA_NOTICE.md`).
- `data/raw/ood/hf/data/train-00000-of-00001.parquet` from the Hugging Face dataset
  `NeoAivara/Waste_Classification_data` (12-class garbage photos) used as the proxy "new photo" test set.
  The 194 proxy candidates are already included as images.
- `data/campus/`: 10 real campus photos, see the next section.

## Campus photos

`data/campus/images/` holds 10 photos taken around campus (`data/campus/scenes.csv` says what each shows).
**They show bins and dumpsters, not single items**, and the classifier takes a single-item photo, so they are not a
scored test set as they stand. Only photos 04, 05, 06 and 07 contain items you can crop. Photo 10 shows
the indoor Recycling and Landfill signs and is used as rule evidence (see the report, Section 3).
Photos 01, 03, 04 and 07 appear to show City of Ann Arbor carts, whose rules can differ from U-M campus rules.

To score DeiT-Tiny on real campus items, label crops (or add close-up photos to `data/campus/images/`):

```bash
# 1. fill data/campus/crop_requests.csv (columns: scene_id,x0,y0,x1,y1,item_type,bin,source_label)
python -I src/make_campus_crops.py --requests data/campus/crop_requests.csv   # -> data/campus/items/manifest.csv
# 2. evaluate the DeiT-Tiny checkpoints (3 seeds each) on them
python -I src/eval_external.py --manifest data/campus/items/manifest.csv --models deit_direct deit_twostage --out results/campus
```

The bin label of every crop is a human decision. The proposal asked for about 90 campus photos checked by two members.

## Second label review

The proposal asks two members to check every label independently. A second reviewer labels the photos blind
(the first reviewer's labels are not shown), then the script compares the two:

```bash
python -I src/second_review.py make                   # all 802 benchmark photos; --sets test for the 242 test photos
# reviewer 2 opens data/review2/review.html in a browser, labels every photo, clicks "Download CSV"
python -I src/second_review.py compare --labels review2_labels.csv
```

`compare` prints the agreement and Cohen's kappa and writes `data/review2/disagreements.csv`. Decide `final_bin`
for each disagreement together, update `data/reviewed/splits.csv`, and report the agreement in REPORT.md Section 3.

## Pipeline

```bash
python -I src/prepare_realwaste.py --sheets   # sample 725 candidates, features, contact sheets
python -I src/dup_groups.py                   # near-duplicate groups (similarity + adjacency)
python -I src/prepare_ood.py --sheets         # 174 proxy candidates + sheets
python -I src/prepare_ood_extra.py --cls biological --n 20
# visual review -> data/reviewed/realwaste_review.csv, ood_review.csv (exceptions only) + review_notes_*.md
python -I src/finalize_splits.py              # -> data/reviewed/splits.csv (group-aware 70/15/15)
python -I src/sweep.py                        # validation LR sweep
python -I src/run_grid.py --lr_head_linear 1e-2 --lr_head_ft 1e-3 --lr_block 1e-4 --epochs 40
python -I src/eval_shift.py                   # brightness / rotation robustness check
python -I src/analyze.py                      # tables + figures in results/
python -I src/predict.py --image photo.jpg --out pred.png   # DeiT-Tiny main model
python -I src/demo.py                         # Gradio demo (DeiT-Tiny item head + rule table) at http://127.0.0.1:7860
```

## Extensions beyond the proposal

```bash
python -I src/make_masks.py                                   # GrabCut masks for background-swap aug
python -I src/run_extensions.py --stages twostage backbones augs
python -I src/prepare_extra_realwaste.py sample               # extra candidates + sheets (review -> realwaste_extra_review.csv)
python -I src/prepare_extra_realwaste.py finalize             # extra_film / extra_random splits
python -I src/run_extensions.py --stages targeted
python -I src/clip_zeroshot.py --model ViT-L-14 --pretrained openai   # CLIP zero-shot items + rule table
python -I src/calibrate.py --runs "lastblock_brightrot_f1.0_s*" --tag main   # temperature scaling + abstention
python -I src/bootstrap.py; python -I src/bootstrap_ext.py    # 95% CIs
python -I src/analyze_extensions.py                           # results/extensions_summary.md + figures
python -I src/demo.py --engine direct                         # DeiT-Tiny 3-way head
python -I src/demo.py --engine dinov2                         # DINOv2-S item head (extension)
python -I src/demo.py --engine clip --clip_model ViT-L-14     # zero-shot engine
```

- `--target fine` trains a 10-way item head (materials with plastic split into rigid / film) and maps it to bins through
  the campus rule table in `common.py` (`FINE_TO_BIN`); `--backbone` selects DeiT-Tiny/Small, DINOv2-S or CLIP ViT-B/32.
- `demo.py` fits temperature scaling and an abstention threshold (80% coverage) on the validation split and shows
  "what to check" hints when the model is not confident.

### DINOv2-S compost follow-up (extension, not the main model)

A later experiment trained a DINOv2-S item head with extra plastic and food photos. On two external sets it improved
compost recall; it is **not** the proposal's model. The original 90-image test includes a source (FLIC trays) that is
also in the added training photos, so that row is not a clean held-out result.
Load it with `python -I src/predict.py --run results/runs/dinov2_small_fine_food_s1 --image photo.jpg`.

| External test | Macro-F1 (previous → current) | Compost recall (previous → current) | Film sent to recycling (previous → current) |
| --- | ---: | ---: | ---: |
| Original 90 images | 0.686 → 0.783 | 58.9% → 86.7% | 34/75 → 29/75 |
| New 54 images | 0.684 → 0.768 | 63.0% → 87.0% | 14/54 → 14/54 |

Results average three seeds. See the [full follow-up report and reproduction commands](results/external_compost_followup/README.md).
The external photos themselves are not committed; `data/DATA_NOTICE.md` lists the manifests and sources.

## Labeling rules (U-M Ann Arbor campus)

| Bin | Items | Source |
| --- | --- | --- |
| recycling | paper, cardboard, cartons, metal cans/tins, rigid plastics #1-2 and #4-7 | OCSI plastics fact sheet; WWRA accepted list |
| compost | food scraps incl. meat, coffee grounds/filters, napkins, paper towels, BPI-certified ware, plant material | OCSI composting page |
| landfill | glass (not accepted on campus), plastic film/bags/foam, wrappers, snack bags, textiles, mixed items | OCSI FAQ; campus waste audit |

Batteries / e-waste / aerosols / construction debris are excluded (not bin items).
Open question: a campus sign (campus_10) lists paper cups under Landfill, and a poster above the bins is headed
"Recycle Plastic Bags". Check both against current U-M guidance before freezing labels.

## Layout

- `src/` code, `data/reviewed/` candidate lists, review decisions and `splits.csv`, `data/review_sheets/` contact sheets
- `data/campus/` campus photos, scene descriptions and the crop/label workflow
- `results/runs/<model>_<aug>_f<frac>_s<seed>/` metrics, predictions, trainable weights; `results/figures/` report figures
- `report/REPORT.md` final report (Markdown copy); the editable version with interactive charts is the Claude Doc
  https://claude.ai/artifact/8HjAba1VnSQBTZdG66xnuq (export to PDF/Word from there)
