# DINOv2-S item classification retest

A frozen DINOv2-S backbone supplies 384-dimensional features for a trained 10-class item head. Bin scores sum the probabilities of the item classes assigned to that bin by the existing campus rule table. Each image contributes one clean view and two fixed brightness and rotation augmentations. Three independently seeded heads were trained for 40 epochs per variant. Checkpoints were selected by bin macro-F1 on the original RealWaste validation split.

| Variant | Training images | Soft plastic training images | Film loss weight |
| --- | ---: | ---: | ---: |
| DINOv2-S item head | 461 | 12 | 1.000 |
| DINOv2-S item head with RealWaste film additions | 480 | 31 | 1.387 |
| DINOv2-S item head with CLICK supplement | 528 | 55 | 1.145 |

The targeted variants scale the film loss by the ratio of rigid plastic to film training examples, with a minimum of 1. The last variant adds 24 flexible packaging examples and 24 same-source recyclable controls to the preceding variant's data. [Supplement and provenance](../../data/dinov2_film_train/README.md)

## Results on the original 90 external images

| Model | Accuracy | Macro-F1 | Film sent to landfill | Film sent to recycling | Rigid plastic sent to recycling | Compost recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeiT-Tiny direct bins | 56.7% | 0.564 | 18/75 | 54/75 | 32/45 | 80.0% |
| DeiT-Tiny items and rules | 60.4% | 0.606 | 21/75 | 54/75 | 28/45 | 78.9% |
| Original DINOv2-S direct bins | 65.9% | 0.648 | 25/75 | 43/75 | 36/45 | 77.8% |
| DINOv2-S item head | 59.6% | 0.578 | 18/75 | 48/75 | 37/45 | 68.9% |
| DINOv2-S item head with RealWaste film additions | 64.8% | 0.644 | 28/75 | 42/75 | 38/45 | 71.1% |
| **DINOv2-S item head with CLICK supplement** | **68.9%** | **0.686** | **40/75** | **34/75** | **40/45** | 58.9% |
| CLIP ViT-L/14 zero-shot items and rules | 82.2% | 0.824 | 22/25 | 2/25 | 11/15 | 80.0% |

The trained-model counts pool predictions from three checkpoints for 25 film images and 15 rigid plastic images. CLIP uses one prediction per image. Relative to the original DINOv2-S, the CLICK variant lowers the rate of film sent to recycling by 12 percentage points and raises correct film routing by 20 points. Its rigid-plastic recycling recall rises by 8.9 points and compost recall falls by 18.9 points. The three CLICK heads' external macro-F1 has a sample standard deviation of 0.083. All three original DINOv2-S checkpoints sent `BD-chips-006` to recycling, and all three CLICK heads routed it to landfill.

The original 90-image manifest and comparison predictions were verified byte-for-byte. The external test informed the choice of the error to target, so this is a follow-up measurement on the same set. Source composition and sample size limit generalization to campus photos.

[Comparison](comparison.csv) · [Per-source metrics](metrics.csv) · [New predictions](predictions.csv) · [Original results](../external/README.md)

## Reproduce

From the project root, with the dependencies from the original evaluation installed, train and evaluate the three new variants.

```powershell
python -I src/train_dino_items.py --device cpu --variants plain film public --supplement data/dinov2_film_train/manifest.csv
python -I src/eval_external.py --device cpu --models dino_items dino_film dino_public --out results/external_dinov2
```

Use the existing prediction entry point with any of the new runs. This example uses the CLICK checkpoint with the highest original validation macro-F1.

```powershell
python -I src/predict.py --run results/runs/dinov2_small_fine_public_s2 --image data/external/images/BD-chips-006.jpg
```
