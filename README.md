# Fish Species Detection using YOLO11

A guided practice project: fine-tuning a pretrained YOLO11n object detector to detect and classify 13 fish species in images.

## Dataset
- **Name:** fish-detection (Roboflow Universe, workspace `zehra-acer`, project `fish-detection-fztlb`, version 5)
- **Link:** https://universe.roboflow.com/zehra-acer/fish-detection-fztlb
- **License:** CC BY 4.0
- **Obtained via:** Kaggle mirror `mahmoodyousaf/fish-dataset`
- **Size:** 8,242 images (6,842 train / 700 validation / 700 test), YOLO format
- **Classes (13):** AngelFish, BlueTang, ButterflyFish, ClownFish, GoldFish, Gourami, MorishIdol, PlatyFish, RibbonedSweetlips, ThreeStripedDamselfish, YellowCichlid, YellowTang, ZebraFish

## Method
- Model: `yolo11n.pt` (pretrained on COCO), fine-tuned with Ultralytics on Google Colab (Tesla T4)
- Image size 640, batch 16, seed 42
- Trained in two stages: 5 epochs, then 15 more epochs resumed from the saved weights (20 epochs in total)

## Results (dataset's test split, 700 images)

| Metric | Value |
|---|---|
| mAP50 | 0.866 |
| mAP50-95 | 0.657 |
| Precision | 0.795 |
| Recall | 0.846 |

Training curves (`results.png`) show train and validation losses decreasing together, with no sign of overfitting. Validation mAP50 reached about 0.94 after the second stage.

Strongest classes on the test split: Gourami (mAP50 0.998), ThreeStripedDamselfish (0.999), ZebraFish (0.993), ClownFish (0.984).
Weakest: YellowCichlid (0.785), PlatyFish (0.806), and ButterflyFish (0.033, but only 3 test instances, so this score is not reliable).

## Limitations
- **Overlapping splits:** a filename check found that about 30% of test images (203 of 672 unique names) and about 49% of validation images also appear in the training set. Reported test numbers are therefore likely optimistic. Video-frame images may add further near-duplicates that this check cannot detect.
- **Uneven class distribution across splits:** AngelFish has no validation instances, and ButterflyFish has only 3 test instances, so some per-class scores are unreliable.
- The dataset contains aquarium and web images, not Red Sea or other natural-habitat footage, so results may not transfer.
- Some labels were polygons; only bounding boxes were used (Ultralytics warning).
- Small model (YOLO11n), short training, no hyperparameter tuning.
- This is a guided practice project, not a novel method.

## Files
- `fish_species_detection_yolo11.ipynb`: training and evaluation notebook
- `best.pt`: trained weights
- `results.png`, `confusion_matrix.png`, `val_predictions.jpg`: result figures

## Credit
Dataset by `zehra-acer` on Roboflow Universe, licensed under CC BY 4.0.
