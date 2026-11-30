# DINOv2-S compost follow-up

The previous item head sent many photographed leftovers to recycling. We trained three follow-up variants on frozen DINOv2-S features. Inference still uses a 10-class item head and the campus sorting rules. Each row averages three seeds. Checkpoints were selected by macro-F1 on the original 99-image RealWaste validation split.

- **Bin-balanced loss** equalizes the effective training weight of the three bins using the prior 528 training images.
- **Bin-balanced + compost loss** adds a weighted binary objective for compost using the same images.
- **Bin-balanced + leftover photos** adds 24 visually reviewed crops of food from separate FLIC trays, for 552 training images. The [training manifest](../../data/dinov2_compost_train/manifest.csv) records those crops and references the prior 48 supplemental training samples. [FLIC release](https://drive.google.com/drive/folders/1IGCjr7y-_zsZfHTsL4CyxdkspTp8Uhnt)

## Original 90-image retest

| Model | Accuracy | Macro-F1 | Compost recall | Film sent to recycling |
| --- | ---: | ---: | ---: | ---: |
| Original DINOv2-S direct bins | 65.9% | 0.648 | 77.8% | 43/75 |
| Previous DINOv2-S item head | 68.9% | 0.686 | 58.9% | 34/75 |
| Bin-balanced loss | 72.2% | 0.723 | 58.9% | 23/75 |
| Bin-balanced + compost loss | 70.0% | 0.700 | 57.8% | 27/75 |
| **Bin-balanced + leftover photos** | **78.9%** | **0.783** | **86.7%** | **29/75** |

The added leftover photographs come from FLIC, a source also represented in the original 90-image test. Training and test use different trays and image files. This retest includes a source that the last model has seen during training.

## New 54-image test

| Model | Accuracy | Macro-F1 | Compost recall | Film sent to recycling |
| --- | ---: | ---: | ---: | ---: |
| Original DINOv2-S direct bins | 59.9% | 0.539 | 94.4% | 24/54 |
| Previous DINOv2-S item head | 67.9% | 0.684 | 63.0% | 14/54 |
| Bin-balanced loss | 67.3% | 0.674 | 61.1% | 12/54 |
| Bin-balanced + compost loss | 72.8% | 0.731 | 74.1% | 13/54 |
| **Bin-balanced + leftover photos** | **76.5%** | **0.768** | **87.0%** | 14/54 |

The new test contains 18 HPI cafeteria leftover images, 18 TACO film images and 18 TACO recyclable images. The recyclable set contains 12 bottles, four cans and two cartons. TACO images are cropped around the annotated main item. The [test manifest](../../data/external_followup/manifest.csv) records source and crop provenance. The test was fixed before its predictions were inspected. A five-bit perceptual-hash screen found no near-duplicate pairs among its images or against the earlier benchmark and supplemental training images. [HPI dataset, CC BY 4.0](https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset) · [TACO source and annotations](https://github.com/pedropro/TACO)

The added-photo model recovers 13 of 54 compost predictions relative to the previous item head on the new set. Film-to-recycling errors stay at 14/54, while correct film routing falls from 40/54 to 38/54. Correct rigid-plastic routing rises from 32/36 to 34/36. The bin-balanced loss variant gives the lowest film-to-recycling error on both sets. The new test focuses on plated leftovers and litter and has limited coverage of campus disposal scenarios.

The original and fresh manifests and 2,160 prediction rows were validated. [All comparison metrics and counts](comparison.csv)

## Reproduce

The manifests provide source locators, preprocessing information, and checksums. Place the prepared
photos at the paths listed in [the original test manifest](../../data/external/external_test.csv),
[the new test manifest](../../data/external_followup/manifest.csv),
[the plastic supplement](../../data/dinov2_film_train/manifest.csv), and
[the food supplement](../../data/dinov2_compost_train/manifest.csv) before running the training or
evaluation commands. The committed checkpoints support single-image inference with any input photo.

```powershell
python -I src/train_dino_items.py --device cpu --variants balanced compost --supplement data/dinov2_film_train/manifest.csv
python -I src/train_dino_items.py --device cpu --variants food --supplement data/dinov2_compost_train/manifest.csv
python -I src/eval_external.py --device cpu --models dinov2 dino_public dino_balanced dino_compost dino_food --out results/external_compost_followup/retest_full
python -I src/eval_external.py --device cpu --models dinov2 dino_public dino_balanced dino_compost dino_food --manifest data/external_followup/manifest.csv --out results/external_compost_followup/fresh_full
```

Run `src/predict.py` with `--run results/runs/dinov2_small_fine_food_s1` for the added-photo checkpoint with the highest original validation macro-F1.
