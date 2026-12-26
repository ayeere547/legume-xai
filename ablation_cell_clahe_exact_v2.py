import os, subprocess, glob, sys, zipfile, json
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "NO GPU. Do not continue: Session > Stop, then start again."

CODE = "/kaggle/input/datasets/amosalale/legume-code"
assert os.path.exists(CODE + "/legume_experiments.py"), "code file not found at " + CODE
W = "/kaggle/working/work"
BEAN = "/kaggle/input/datasets/amosalale/bean-leaves-original"
GN   = "/kaggle/input/datasets/warcoder/groundnut-plant-leaf-data"
SOY = None
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    if any(d.lower().startswith("sudden death") for d in dirs):
        SOY = root; break
print("SOY =", SOY)
assert SOY, "SOYBEAN DATASET NOT ATTACHED"

ABLATION_PY = r'''#!/usr/bin/env python3
"""Chapter 3 promises: (a) CLAHE on/off ablation, (b) small sensitivity check (3 vs 4 conv blocks,
dropout 0.3 vs 0.5), and (c) saved model checkpoints. Same split, same 5 folds, same per-fold seeds
(SPLIT_SEED + fold), same training recipe as legume_experiments.py. Only the named factor changes.

  python ablation.py noclahe  --code DIR --work W ...   custom CNN, CLAHE off, 5-fold CV
  python ablation.py sens     --code DIR --work W ...   custom CNN, 3 blocks and dropout 0.3, CV on folds 0,1
  python ablation.py final    --code DIR --work W ...   custom CNN final retrain, 5 seeds, weights kept
"""
import argparse, json, shutil, sys, os
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["noclahe", "sens", "final", "noclahe_debug", "noclahe_debug2", "clahe_exact"])
ap.add_argument("--code", required=True); ap.add_argument("--work", required=True)
ap.add_argument("--audit_dir", required=True); ap.add_argument("--bean_dir", required=True)
ap.add_argument("--groundnut_dir", required=True); ap.add_argument("--soybean_dir", required=True)
ap.add_argument("--cv_dir", default="", help="folder with the original custom_fold*.json (final mode needs them)")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_epochs", type=int, default=0)
A = ap.parse_args()
sys.path.insert(0, A.code)
import legume_experiments as L

W = Path(A.work)

def ns(**kw):
    d = dict(work=str(W), no_pretrained=False, no_mixed=False, limit=A.limit, max_epochs=A.max_epochs,
             keep_ckpt=False, force=False, threads=8, skip_check=False, audit_dir=A.audit_dir,
             bean_dir=A.bean_dir, groundnut_dir=A.groundnut_dir, soybean_dir=A.soybean_dir,
             models="custom", folds=A.folds, seeds="42,52,62,72,82", cmd="cv")
    d.update(kw); return argparse.Namespace(**d)

# all variants read the same image cache; each variant writes its own results folder
CACHE = W / "cache"
L.cache_dir = lambda a: (CACHE.mkdir(parents=True, exist_ok=True) or CACHE)

def no_clahe(f):
    import cv2
    im = cv2.imread(f, cv2.IMREAD_COLOR)
    if im is None: raise RuntimeError(f"cannot read {f}")
    im = cv2.resize(im, (L.IMG, L.IMG), interpolation=cv2.INTER_AREA)
    return im[:, :, ::-1].copy()          # RGB uint8, identical to load_one except for the CLAHE step

def mean_std_exact(X, idx):
    """Same quantity as legume_experiments.mean_std, but accumulated in float64. The original sums float32
    values over ~25 million pixels per batch, which loses precision and can even give a NaN standard deviation."""
    import numpy as np
    s = np.zeros(3); ss = np.zeros(3); n = 0
    for i in range(0, len(idx), 256):
        b = X[idx[i:i + 256]].astype(np.float64) / 255.0
        s += b.sum((0, 1, 2)); ss += (b ** 2).sum((0, 1, 2)); n += b.shape[0] * L.IMG * L.IMG
    m = s / n
    mean, std = m.astype(np.float32), np.sqrt(ss / n - m ** 2).astype(np.float32)
    print("[mean_std_exact] mean", mean, "std", std)
    return mean, std

def custom_variant(blocks, dropout):
    def build(name, pretrained=True):
        assert name == "custom"
        from tensorflow import keras
        K = keras.layers
        inp = keras.Input((L.IMG, L.IMG, 3)); x = inp
        for f in (32, 64, 128, 256)[:blocks]:
            for _ in range(2):
                x = K.Conv2D(f, 3, padding="same", activation="relu")(x)
                x = K.BatchNormalization()(x)
            x = K.MaxPooling2D(2)(x)
        x = K.GlobalAveragePooling2D()(x)
        x = K.Dense(256, activation="relu")(x)
        x = K.Dropout(dropout)(x)
        m = keras.Model(inp, K.Dense(L.NC, activation="softmax", dtype="float32")(x), name="custom_cnn")
        print(f"[variant] blocks={blocks} dropout={dropout} params={m.count_params():,}")
        return m
    return build

def cv_variant(tag, blocks, dropout, folds):
    L.build_model = custom_variant(blocks, dropout)
    a = ns(work=str(W / tag), folds=folds, cmd="cv")
    L.cmd_cv(a)

def prep():
    if os.environ.get("ABL_SKIP_PREP"): print("prep skipped (smoke test)"); return
    L.cmd_prep(ns(work=str(W), cmd="prep"))

if A.mode == "noclahe":
    L.load_one = no_clahe
    L.mean_std = mean_std_exact        # the original mean_std returns NaN for these images
    prep()
    cv_variant("noclahe", 4, 0.5, A.folds)

elif A.mode == "clahe_exact":
    # control for the ablation: CLAHE on, same code as the baseline, but with the exact mean/std
    L.mean_std = mean_std_exact
    prep()
    cv_variant("clahe_exact", 4, 0.5, A.folds)

elif A.mode == "noclahe_debug":
    # The first CLAHE-off run collapsed (every fold predicted one class, best epoch 1). Find out why:
    # print image statistics, then train fold 0 for 6 epochs with mixed precision and again without it.
    import numpy as np, tensorflow as tf
    L.load_one = no_clahe
    prep()
    X = np.load(CACHE / "images_224.npy", mmap_mode="r")
    sub = np.asarray(X[::50]).astype("float32")
    print("[stats] shape", X.shape, "dtype", X.dtype, "min", sub.min(), "max", sub.max(),
          "mean/channel", sub.mean((0, 1, 2)).round(1), "std/channel", sub.std((0, 1, 2)).round(1),
          "nan", bool(np.isnan(sub).any()))
    print("[stats] fraction of all-black images:", float((sub.reshape(len(sub), -1).max(1) == 0).mean()))
    cv_variant("dbg_mixed", 4, 0.5, "0")
    tf.keras.mixed_precision.set_global_policy("float32")
    L.build_model = custom_variant(4, 0.5)
    L.cmd_cv(ns(work=str(W / "dbg_float32"), folds="0", no_mixed=True, cmd="cv"))

elif A.mode == "noclahe_debug2":
    # Pinpoint the failure: same checks on the CLAHE-off cache and on the normal CLAHE-on cache (control).
    import numpy as np, tensorflow as tf
    from tensorflow import keras
    orig_load = L.load_one
    for tag, fn in (("RAW (CLAHE off)", no_clahe), ("CLAHE on (control)", orig_load)):
        L.load_one = fn
        CACHE = W / ("cache_raw" if fn is no_clahe else "cache_clahe")
        L.cache_dir = lambda a, c=CACHE: (c.mkdir(parents=True, exist_ok=True) or c)
        L.cmd_prep(ns(work=str(W), cmd="prep"))
        D = L.Data(ns(work=str(W)))
        tr = D.idx("dev", not_fold=0)
        mean, std = L.mean_std(D.X, tr)
        print(f"\n##### {tag}: mean {mean} std {std}")
        sub = D.X[tr[::40]].astype("float32")
        print("pixels min/max", sub.min(), sub.max(), "| images that are constant:",
              int((sub.reshape(len(sub), -1).std(1) == 0).sum()), "of", len(sub))
        ds = L.make_ds(D, tr, mean, std, True, np.random.RandomState(0))
        xb, yb = next(iter(ds))
        xb = xb.numpy(); print("first training batch: nan", bool(np.isnan(xb).any()), "inf", bool(np.isinf(xb).any()),
                               "min", xb.min(), "max", xb.max(), "std", xb.std())
        keras.utils.set_random_seed(42)
        m = L.build_model("custom"); L.compile_model(m, "custom", 1e-3)
        out = m.predict(xb, verbose=0); print("untrained model output has nan:", bool(np.isnan(out).any()))
        h = m.fit(ds.take(60), epochs=2, verbose=2)
        print("loss per epoch (60 batches each):", h.history["loss"])

elif A.mode == "sens":
    prep()
    cv_variant("blocks3", 3, 0.5, "0,1")
    cv_variant("drop03", 4, 0.3, "0,1")

else:  # final
    assert A.cv_dir, "--cv_dir with the original custom_fold*.json is required"
    prep()
    dst = W / "final_rerun" / "results" / "cv"; dst.mkdir(parents=True, exist_ok=True)
    for f in Path(A.cv_dir).glob("custom_fold*.json"): shutil.copy(f, dst / f.name)
    L.cmd_final(ns(work=str(W / "final_rerun"), keep_ckpt=True, cmd="final"))
print("ABLATION MODE DONE:", A.mode)
'''
open("/kaggle/working/ablation.py", "w").write(ABLATION_PY)

# the five custom-CNN CV results from the original run (baseline: CLAHE on, 4 blocks, dropout 0.5)
CV = {"custom_fold0.json": {"model": "custom", "fold": 0, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 65}, "minutes": 55.0, "accuracy": 0.9691304347826087, "macro_precision": 0.9613396756903746, "macro_recall": 0.9593005344154204, "macro_f1": 0.9568608930905815, "weighted_f1": 0.9690330121568047}, "custom_fold1.json": {"model": "custom", "fold": 1, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 58}, "minutes": 49.4, "accuracy": 0.9743478260869565, "macro_precision": 0.9809284143446144, "macro_recall": 0.9752785047246103, "macro_f1": 0.9778727850615406, "weighted_f1": 0.9743507061372609}, "custom_fold2.json": {"model": "custom", "fold": 2, "n_train": 9199, "n_val": 2299, "best_epochs": {"main": 66}, "minutes": 54.2, "accuracy": 0.9778164419312745, "macro_precision": 0.9849403494863272, "macro_recall": 0.9845323895986465, "macro_f1": 0.9846762149897482, "weighted_f1": 0.9778256172876079}, "custom_fold3.json": {"model": "custom", "fold": 3, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 67}, "minutes": 55.2, "accuracy": 0.9769565217391304, "macro_precision": 0.9882545298436233, "macro_recall": 0.967815131543636, "macro_f1": 0.9766675362593027, "weighted_f1": 0.976902717143345}, "custom_fold4.json": {"model": "custom", "fold": 4, "n_train": 9199, "n_val": 2299, "best_epochs": {"main": 57}, "minutes": 49.4, "accuracy": 0.9730317529360591, "macro_precision": 0.9837378726564159, "macro_recall": 0.9799171930269958, "macro_f1": 0.9816479705459127, "weighted_f1": 0.9730044679497855}}
os.makedirs("/kaggle/working/cv_orig", exist_ok=True)
for name, row in CV.items():
    json.dump(row, open("/kaggle/working/cv_orig/" + name, "w"))

r = subprocess.run([sys.executable, "/kaggle/working/ablation.py", "clahe_exact", "--code", CODE, "--work", W,
                    "--audit_dir", CODE, "--bean_dir", BEAN, "--groundnut_dir", GN, "--soybean_dir", SOY,
                    "--cv_dir", "/kaggle/working/cv_orig"], text=True)
assert r.returncode == 0, "ablation step failed"

with zipfile.ZipFile("/kaggle/working/results_ablation_clahe_on_exact.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(W + "/**/*", recursive=True):
        if os.path.isfile(f) and "/cache" not in f:
            z.write(f, os.path.relpath(f, W))
print("DONE ->", "/kaggle/working/results_ablation_clahe_on_exact.zip")
