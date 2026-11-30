# External waste photo test set

This benchmark contains 90 samples with one principal waste item or food portion per image. Ground truth follows the U‑M Ann Arbor ordinary three-bin rules. The photos come from four public sources outside the RealWaste and proxy splits. They were selected and labeled before inference. The existing checkpoints and CLIP prompts are used as released. [U‑M Where to Throw](https://ocsi.umich.edu/resources/where-to-throw/)

| Source | Recycling | Compost | Landfill | Total |
| --- | ---: | ---: | ---: | ---: |
| BDWaste | 2 | 11 | 4 | 17 |
| FLIC | 0 | 18 | 0 | 18 |
| ScanYourTrash | 10 | 0 | 10 | 20 |
| TACO | 18 | 1 | 16 | 35 |
| **Total** | **30** | **30** | **30** | **90** |

Candidate images were reviewed visually for a recognizable principal item, label ambiguity and repeated views. ScanYourTrash contributes one frame per selected video. FLIC images are square crops around one leftover dish on a post-meal tray. The other images preserve their source framing. The files were saved as JPEGs with a maximum side of 1,024 pixels. TACO photos use the source's 640-pixel renditions.

`external_test.csv` records the source and original locator of every sample, the source class, the reviewed item and bin labels, and the hashes of the downloaded and evaluated files. FLIC crop coordinates refer to the source file after EXIF orientation correction. TACO's per-image license field is reproduced in the manifest, or marked unspecified when the field is absent. The local photo copies are for evaluation. Check each image's source and terms before redistributing it.

- BDWaste v1. Mohona Akter and colleagues, CC BY 4.0. [Mendeley Data](https://data.mendeley.com/datasets/96g5pgfnfw/1)
- FLIC v1.1. Flavio Piccoli and colleagues, CC BY 4.0. [Paper](https://doi.org/10.3390/app16115465) · [Public release](https://drive.google.com/drive/folders/1IGCjr7y-_zsZfHTsL4CyxdkspTp8Uhnt)
- ScanYourTrash Workshop 1. Natalie Basedow and colleagues, CC BY 4.0. [Zenodo version 1](https://zenodo.org/records/18768641)
- TACO. Pedro F. Proença and Pedro Simões. [Dataset and annotations](https://github.com/pedropro/TACO)

The benchmark measures transfer to these public photos. The location of each sample follows its public source metadata. Source and bin are partly confounded because FLIC supplies only compost and ScanYourTrash supplies plastics. Per-source scores describe each source's selected class mix. CLIP pretraining overlap with public photos is unknown.
