# External waste photo results

All four configurations were evaluated on the same 90 images. The trained configurations use the mean and sample standard deviation over the three released checkpoints. CLIP uses one zero-shot run with the original item prompts and campus rule table. The base repository commit is `03b51d2ce0284a7527f5d95ccaf6c23faff6f8e4`.

| Model | Accuracy | Macro-F1 | Recycling recall | Compost recall | Landfill recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeiT-Tiny, direct bins | 56.7% ± 2.9 pp | 0.564 ± 0.032 | 60.0% | 80.0% | 30.0% |
| DeiT-Tiny, item head and rule table | 60.4% ± 3.9 pp | 0.606 ± 0.032 | 67.8% | 78.9% | 34.4% |
| DINOv2-S, direct bins | 65.9% ± 5.0 pp | 0.648 ± 0.057 | 78.9% | 77.8% | 41.1% |
| CLIP ViT-L/14, zero-shot items and rule table | 82.2% | 0.824 | 80.0% | 80.0% | 86.7% |

CLIP classified 74 of 90 samples correctly. It classified 22 of the 25 soft packaging and plastic film samples correctly. The two DeiT-Tiny configurations each classified 54 of 75 such predictions as recycling across the three checkpoints. Plastic film is the clearest error to target in the trained models.

| Model | BDWaste (17) | FLIC (18) | ScanYourTrash (20) | TACO (35) |
| --- | ---: | ---: | ---: | ---: |
| DeiT-Tiny, direct bins | 56.9% | 87.0% | 51.7% | 43.8% |
| DeiT-Tiny, item head and rule table | 60.8% | 81.5% | 50.0% | 55.2% |
| DINOv2-S, direct bins | 66.7% | 75.9% | 60.0% | 63.8% |
| CLIP ViT-L/14, zero-shot items and rule table | 88.2% | 77.8% | 95.0% | 74.3% |

The source rows have different class mixes. For example, FLIC contains only leftover food, and ScanYourTrash contains only rigid and flexible plastic. Source-level macro-F1 averages over the true classes represented within that source. See the [sample selection and provenance](../../data/external/README.md).

## Reproduce the comparison

Run from the repository root with PyTorch 2.6, torchvision 0.21, timm 1.0.15 and open-clip-torch 2.32.0. The evaluation also uses Pillow, NumPy and scikit-learn.

```powershell
python -I src/eval_external.py --device cpu
```

Use `--clip-cache` to point to a directory with the official CLIP checkpoint already downloaded. The evaluator writes [metrics.csv](metrics.csv) and [predictions.csv](predictions.csv). The 900 prediction rows and 20 aggregate and source rows were independently checked against the manifest and recomputed metrics. The 90 samples were checked for byte duplicates and screened with a 64-bit perceptual hash against one another and the 840 images listed in the original split manifest. No pairs met the screening threshold of five differing bits.
