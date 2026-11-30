# Supplemental training images for film recognition

The 48 samples are visually reviewed crops from the train split of Manjit Baishya's CLICK Trash Dataset, version 2. The source release uses CC BY 4.0. Each crop centers the annotated item and is resized to at most 750 pixels. [CLICK Trash archive](https://data.mendeley.com/datasets/htcvvz6fm2/2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Reviewed item type | Count |
| --- | ---: |
| Plastic film and flexible packaging | 24 |
| Rigid plastic | 20 |
| Metal | 2 |
| Paper | 2 |

The supplemental set balances soft plastics with recycling controls photographed under the same outdoor conditions. The manifest records source images, annotation IDs, crop coordinates, and checksums. Its 48 crops were screened against the 90 external images and one another with SHA-256 and a 64-bit perceptual hash. At a threshold of five differing bits, no near-duplicate pairs were flagged.
