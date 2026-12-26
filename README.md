# Explainable AI for legume crop disease detection

Code and supporting files for the MSc ICT dissertation *An Explainable AI Framework for Automated Legume Crop Disease Detection Using Deep Learning and Image Processing* (Norbert Awinzure Apandago, University of Technology and Applied Sciences, Navrongo, 2026).

The study compares a compact custom CNN with VGG16, ResNet50 and MobileNetV2 on a consolidated, de-duplicated corpus of 13,528 soybean, groundnut and common bean leaf images in 14 classes, and evaluates Grad-CAM and LIME explanations.

## Contents
All files are in the top folder.
| Files | What they are |
|---|---|
| `audit_chunked.py`, `finalize_audit.py`, `audit_config.json` | Dataset audit: label harmonisation, exact and near-duplicate detection, cluster assignment |
| `legume_experiments.py` | The main pipeline: prep, cross-validation, model selection, final runs, report |
| `ablation.py` | CLAHE and design checks, and the repeat of the final runs with saved weights |
| `explain.py`, `iou_analysis.py` | Grad-CAM and LIME analysis, and overlap with annotated lesions |
| `*_cell*.py` | The notebook cells used to launch the longer runs on Kaggle |
| `*_cluster_assignments.csv`, `*_near_dup_log.csv`, `data_manifest.json`, `manifest_table_3_2a.csv`, `excluded_classes.csv` | Audit outputs. The manifest file name keeps the old table number from an earlier draft; it is Table 3.3 in the final dissertation |
| `explain_sample.json`, `annotations_Norbert_Apandago.json`, `iou_per_image.csv`, `iou_summary.json` | The 90-image explanation sample, lesion annotations, annotation tool and overlap results |
| `RUNBOOK.md` | Step-by-step run instructions |

## Data
The images are **not** included (and the annotation tool, which embeds the leaf photos, is not published either; `explain.py sample` rebuilds it from your own copy of the data). They come from three public Kaggle collections (bean, groundnut and soybean leaf images, listed in Table 3.3 of the dissertation). Download them from Kaggle under their own licences and pass the folders to `prep`.

## Run order
```
python legume_experiments.py prep   --work W --audit_dir . --bean_dir ... --groundnut_dir ... --soybean_dir ...
python legume_experiments.py cv     --work W
python legume_experiments.py select --work W
python legume_experiments.py final  --work W
python legume_experiments.py report --work W
```
Every run writes a JSON file, so an interrupted session resumes by repeating the command. `prep` stops with an error if a class count differs from the dissertation or a near-duplicate cluster falls on both sides of a split. See `RUNBOOK.md` for the Kaggle setup and the explainability steps.

## Notes
- GPU runs are not bit-for-bit repeatable. A repeat of the seed-42 custom CNN gave 96.31% test accuracy against 97.78% originally (dissertation Section 4.9.1).
- The input standardisation statistics were estimated in float32, which was inexact. The dissertation reports the problem and its measured effect (Section 4.4.2).
- The script paths in the `*_cell*.py` files are the author's Kaggle paths and must be changed to yours.

## Citation
Apandago, N. A. (2026). *An Explainable AI Framework for Automated Legume Crop Disease Detection Using Deep Learning and Image Processing* [MSc dissertation]. University of Technology and Applied Sciences, Navrongo.

## Licence
MIT. See `LICENSE`.
