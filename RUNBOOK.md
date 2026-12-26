# Five-seed experiments: how to run

Files in this folder
- legume_experiments.py  (the whole pipeline)
- bean/groundnut/soybean_cluster_assignments.csv  (your audit output, defines the 13,528 images, 14 classes and near-duplicate clusters)

## 1. Set up Kaggle
1. New Notebook, Accelerator = GPU T4 x1 (not P100 if you can avoid it), Internet = On (needed once for ImageNet weights).
2. Add the three source datasets as inputs (the ones you downloaded on 30 July 2026: bean 2581570, groundnut and soybean, same IDs as Table 3.2a).
3. Upload this folder as a private Kaggle dataset (call it legume-code) and add it as an input.
4. Run `!ls /kaggle/input/*` once to see the three dataset folder names, you need them in step 2.

## 2. Commands (one cell each)
```
CODE=/kaggle/input/legume-code
W=/kaggle/working/work
!pip -q install tabulate
!python $CODE/legume_experiments.py prep --work $W --audit_dir $CODE --bean_dir /kaggle/input/<bean> --groundnut_dir /kaggle/input/<groundnut> --soybean_dir /kaggle/input/<soybean>
```
prep stops with an error if any class count differs from Table 3.2a, if a file is missing, or if a near-duplicate cluster lands on both sides of a split. If it runs through, the data matches the thesis.

```
!python $CODE/legume_experiments.py cv --work $W            # Stage 2, 20 runs
!python $CODE/legume_experiments.py select --work $W        # Stage 3
!python $CODE/legume_experiments.py final --work $W         # Stages 4-5, 20 runs
!python $CODE/legume_experiments.py report --work $W
```
- Every finished run writes a JSON file, so if the session dies or hits the time limit, rerun the same command and it carries on where it stopped.
- Do it in pieces if you need to: `cv --models custom --folds all`, `final --models custom --seeds 42,52,62,72,82`, and so on.
- Rough GPU time on a T4 (my estimate, not measured): custom CNN 10 to 20 min per run, MobileNetV2 similar, ResNet50 25 to 40 min, VGG16 45 to 75 min. Whole thing is about 15 to 25 hours, so plan for 2 to 4 sessions. Kaggle gives about 30 GPU hours a week.
- Before the real run, test with: `... cv --work /kaggle/working/smoke --models custom --folds 0 --limit 200 --max_epochs 1` (delete the smoke folder after).

## 3. What comes back
Zip `/kaggle/working/work/results` and send it to me. The key files are in results/report:
table_overall_mean_sd.csv, table_per_crop_mean_sd.csv, table_per_class_mean_sd.csv, table_mcnemar.csv,
cv_summary.csv, selected.json, confusion_*.png, environment.json (GPU and library versions for Table 3.5).
Do not edit any numbers by hand. I will put them into Chapter 4 and tick the row.

## 4. Wording in Chapter 3 to align with what the code does
- ReduceLROnPlateau: factor 0.5, patience 4 (custom CNN) or 3 (baselines), minimum LR 1e-6, monitored on validation loss. Section 3.8 does not give these numbers yet.
- Early stopping and checkpoints monitor validation loss; weights of the best epoch are restored.
- Baselines use AdamW (decoupled weight decay 1e-4). Table 3.3a says "Adam" plus weight decay, so say "Adam with decoupled weight decay (AdamW)".
- The custom CNN uses plain Adam, no weight decay (Table 3.4).
- Stage 4 has no validation set, so the final retrain runs for a fixed number of epochs: the mean best epoch from the 5 CV folds, per phase. Say this in Section 3.11.
- Loss is sparse categorical cross-entropy, mathematically identical to categorical cross-entropy with one-hot labels.
- Test split and CV folds are fixed (seed 42). The five seeds change weight initialisation, shuffling and augmentation only. SD is the sample SD (n-1).
- McNemar compares the custom CNN with each baseline, per seed. The headline in Chapter 4 should be seed 42, with the other four seeds shown as a robustness check.
- The test set is 15% by cluster, so the exact share lands near 15% but not exactly (prep prints it).
- The code was tested end to end here on a small synthetic dataset on CPU (TensorFlow 2.21). The ImageNet-weight download and GPU speed were not tested. Table 3.5 says TF 2.15, so replace it with whatever environment.json reports.
