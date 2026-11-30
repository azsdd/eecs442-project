# Data included in this repository

## External photo manifests

Obtain the external photo inputs from their original releases. The manifests record each image's
local path, source locator, item label, and checksums. Preserve the authors' attribution and apply
any recorded crop when preparing images for evaluation.

- [Original external test](external/README.md) and [90-image manifest](external/external_test.csv)
- [Follow-up test manifest](external_followup/manifest.csv) and [source details](../results/external_compost_followup/README.md#new-54-image-test)
- [Plastic training supplement](dinov2_film_train/README.md) and [manifest](dinov2_film_train/manifest.csv)
- [Combined plastic and food training supplement](dinov2_compost_train/manifest.csv). FLIC crop coordinates use
  the RGB source resized to a maximum side of 1,024 pixels. [FLIC release](https://drive.google.com/drive/folders/1IGCjr7y-_zsZfHTsL4CyxdkspTp8Uhnt)

## Original benchmark

- `raw/realwaste/extracted/realwaste-main/RealWaste/<Material>/*.jpg`: the 905 RealWaste images that appear in
  `reviewed/realwaste_candidates.csv`, `reviewed/realwaste_extra_candidates.csv` and `reviewed/splits.csv`
  (660 benchmark images + extra-annotation candidates + reviewed-but-excluded candidates). They are a subset of
  RealWaste (Single, Iranmanesh, Raad, 2023; UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/908/realwaste),
  licensed CC BY-NC-SA 4.0, redistributed here for non-commercial academic use with attribution. The full dataset
  (4,752 images, 656 MB zip) is not included; download it from the link above to rerun the sampling scripts.
- `raw/ood/images/<class>/*.jpg`: the 194 proxy "new photo" candidates (142 kept) extracted from the Hugging Face
  dataset `NeoAivara/Waste_Classification_data` (Apache-2.0), resized to at most 640 px. The 257 MB parquet is not
  included.
- `reviewed/`: our own annotations (candidate lists, review decisions, notes, splits), `review_sheets/`: the contact
  sheets used for the visual review, `masks/`: GrabCut foreground masks used by the background-swap augmentation.
