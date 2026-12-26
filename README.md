# Explainable AI for legume crop disease detection

Code and supporting files for the MSc ICT dissertation *An Explainable AI Framework for Automated Legume Crop Disease Detection Using Deep Learning and Image Processing* (Norbert Awinzure Apandago, University of Technology and Applied Sciences, Navrongo, 2026).

The study compares a compact custom CNN with VGG16, ResNet50 and MobileNetV2 on a consolidated, de-duplicated corpus of 13,528 soybean, groundnut and common bean leaf images in 14 classes, and evaluates Grad-CAM and LIME explanations.

## Contents
| Folder | What it holds |
|---|---|
| `src/` | `audit_chunked.py`, `finalize_audit.py`, `audit_config.json` (dataset audit); `legume_experiments.py` (prep, cross-validation, selection, final runs, report); `ablation.py` (CLAHE and design checks, saved-weights repeat); `explain.py` (Grad-CAM and LIME); `iou_analysis.py` (overlap with annotated lesions) |
| `kaggle_cells/` | The notebook cells used to launch the longer runs on Kaggle |
| `data_audit/` | Cluster assignments, near-duplicate logs and the manifest produced by the audit |
| `explainability/` | The 90-image explanation sample, the lesion annotations, the annotation tool, and the overlap results |
| `docs/RUNBOOK.md` | Step-by-step run instructions |

## Data
The images are **not** included. They come from three public Kaggle collections (bean, groundnut and soybean leaf images, listed in Table 3.2a of the dissertation). Download them from Kaggle under their own licences and pass the folders to `prep`.

## Run order
```
python src/legume_experiments.py prep   --work W --audit_dir data_audit --bean_dir ... --groundnut_dir ... --soybean_dir ...
python src/legume_experiments.py cv     --work W
python src/legume_experiments.py select --work W
python src/legume_experiments.py final  --work W
python src/legume_experiments.py report --work W
```
Every run writes a JSON file, so an interrupted session resumes by repeating the command. `prep` stops with an error if a class count differs from the dissertation or a near-duplicate cluster falls on both sides of a split. See `docs/RUNBOOK.md` for the Kaggle setup and the explainability steps.

## Notes
- GPU runs are not bit-for-bit repeatable. A repeat of the seed-42 custom CNN gave 96.31% test accuracy against 97.78% originally (dissertation Section 4.9.1).
- The input standardisation statistics were estimated in float32, which was inexact. The dissertation reports the problem and its measured effect (Section 4.4.2).
- The script paths in `kaggle_cells/` are the author's Kaggle paths and must be changed to yours.

## Citation
Apandago, N. A. (2026). *An Explainable AI Framework for Automated Legume Crop Disease Detection Using Deep Learning and Image Processing* [MSc dissertation]. University of Technology and Applied Sciences, Navrongo.

## Licence
No licence has been chosen yet. Add one (for example MIT) before making the repository public.
