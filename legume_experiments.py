#!/usr/bin/env python3
"""
Experiments for "An Explainable AI Framework for Automated Legume Crop Disease
Detection" (Norbert Apandago).  Implements thesis Sections 3.3-3.4, 3.5, 3.6,
3.8, 3.9a, 3.10.1 and 3.11 / Table 3.4a, nothing more.

Stages (run in this order, each one is resumable, finished runs are skipped):
  prep    build the 14-class table from the audit CSVs, cluster-aware 85/15 split,
          5 stratified-group folds on the 85% pool, cache 224x224 CLAHE images
  cv      Stage 2: 5-fold CV for custom CNN, VGG16, ResNet50, MobileNetV2
  select  Stage 3: pick the model with the best mean CV macro-F1 (CV data only)
  final   Stages 4-5: retrain on the full 85% pool for each seed, evaluate on the
          untouched 15% test set once per (model, seed)
  report  mean +/- SD tables, per-crop, per-class, confusion matrices, McNemar

Run `python legume_experiments.py <stage> -h` for options.
"""
import argparse, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Fixed experimental design (taken from the thesis, do not change casually)
# ----------------------------------------------------------------------------
CLASSES = [
    "Soybean_BacterialBlight", "Soybean_BrownSpot", "Soybean_PowderyMildew",
    "Soybean_SuddenDeathSyndrome", "Soybean_YellowMosaic",
    "Groundnut_EarlyLeafSpot", "Groundnut_LateLeafSpot", "Groundnut_EarlyRust",
    "Groundnut_Rust", "Groundnut_NutritionDeficiency", "Groundnut_Healthy",
    "Bean_AngularLeafSpot", "Bean_BeanRust", "Bean_Healthy",
]
NC = len(CLASSES)
CROP_OF = {c: c.split("_")[0] for c in CLASSES}
CROPS = ["Soybean", "Groundnut", "Bean"]
EXPECTED = {  # Table 3.2a / data_manifest.json, 13,528 images in total
    "Soybean_BacterialBlight": 49, "Soybean_BrownSpot": 29, "Soybean_PowderyMildew": 23,
    "Soybean_SuddenDeathSyndrome": 110, "Soybean_YellowMosaic": 110,
    "Groundnut_EarlyLeafSpot": 2373, "Groundnut_LateLeafSpot": 2393,
    "Groundnut_EarlyRust": 1224, "Groundnut_Rust": 1616,
    "Groundnut_NutritionDeficiency": 1791, "Groundnut_Healthy": 2644,
    "Bean_AngularLeafSpot": 388, "Bean_BeanRust": 393, "Bean_Healthy": 385,
}
MODELS = ["custom", "vgg16", "resnet50", "mobilenet"]
SEEDS = [42, 52, 62, 72, 82]
SPLIT_SEED = 42          # test split and CV folds are fixed; only training randomness varies by seed
IMG = 224
BATCH = 32
TEST_FRAC = 0.15
OVERSAMPLE_TO = 0.70     # Section 3.4: minority classes up to 70% of the crop's majority class
ALPHA, N_COMP = 0.05, 3
ALPHA_ADJ = ALPHA / N_COMP   # 0.0167

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
def wdir(a):
    return Path(a.work)

def cache_dir(a):
    p = wdir(a) / "cache"; p.mkdir(parents=True, exist_ok=True); return p

def res_dir(a, sub):
    p = wdir(a) / "results" / sub; p.mkdir(parents=True, exist_ok=True); return p

# ----------------------------------------------------------------------------
# prep
# ----------------------------------------------------------------------------
def resolve(rel, base):
    """CSV paths look like raw/<source>/<...>. Find the file under `base`,
    dropping leading folders until it exists (zip layouts differ a little)."""
    parts = Path(rel).parts[2:]
    for k in range(len(parts)):
        p = Path(base).joinpath(*parts[k:])
        if p.exists():
            return str(p)
    return None

def load_one(f):
    import cv2
    im = cv2.imread(f, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot read {f}")
    im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))   # Section 3.3
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return bgr[:, :, ::-1].copy()   # RGB uint8

def cluster_split(df, test_frac, seed):
    """Per class, move whole near-duplicate clusters to the test set until ~15% of
    that class is reached. Every class gets at least one test cluster."""
    rng = np.random.RandomState(seed)
    test_rows = []
    for _, g in df.groupby("label"):
        sizes = g.groupby("cluster_id").size()
        order = rng.permutation(sizes.index.values)
        target, acc = test_frac * len(g), 0
        for cl in order:
            n = int(sizes[cl])
            if acc >= target:
                break
            if acc > 0 and (acc + n - target) > (target - acc):
                continue   # would overshoot by more than we would undershoot
            test_rows.extend(g.index[g.cluster_id == cl].tolist()); acc += n
    return set(test_rows)

def cmd_prep(a):
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.model_selection import StratifiedGroupKFold
    audit = Path(a.audit_dir)
    dirs = {"bean": a.bean_dir, "groundnut": a.groundnut_dir, "soybean": a.soybean_dir}
    df = pd.concat([pd.read_csv(audit / f"{s}_cluster_assignments.csv") for s in dirs], ignore_index=True)
    df = df[df.controlled_class.isin(CLASSES)].reset_index(drop=True)
    counts = df.controlled_class.value_counts().to_dict()
    bad = {c: (counts.get(c, 0), n) for c, n in EXPECTED.items() if counts.get(c, 0) != n}
    if bad and not a.skip_check:
        sys.exit(f"Class counts differ from Table 3.2a (found, expected): {bad}")
    df["file"] = [resolve(p, dirs[s]) for p, s in zip(df.path, df.source)]
    miss = df.file.isna().sum()
    if miss:
        print(df[df.file.isna()].path.head(5).tolist())
        sys.exit(f"{miss} image files not found. Check --bean_dir/--groundnut_dir/--soybean_dir.")
    df["label"] = df.controlled_class
    df["crop"] = df.label.map(CROP_OF)
    df["y"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
    test = cluster_split(df, TEST_FRAC, SPLIT_SEED)
    df["split"] = ["test" if i in test else "dev" for i in df.index]
    df["fold"] = -1
    dev = df[df.split == "dev"]
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, va) in enumerate(sg.split(dev, dev.y, dev.cluster_id)):
        df.loc[dev.index[va], "fold"] = k
    # leakage check: no cluster on both sides of any split
    for k in range(5):
        va_c = set(df[df.fold == k].cluster_id); tr_c = set(df[(df.split == "dev") & (df.fold != k)].cluster_id)
        assert not (va_c & tr_c), f"cluster leakage between fold {k} and training folds"
    assert not (set(df[df.split == "test"].cluster_id) & set(dev.cluster_id)), "cluster leakage dev/test"
    print("images:", len(df), "| dev:", (df.split == "dev").sum(), "| test:", (df.split == "test").sum(),
          f"({(df.split == 'test').mean():.1%})")
    print(df.groupby(["label", "split"]).size().unstack(fill_value=0))
    print("Classes missing from a CV validation fold:",
          [(c, k) for c in CLASSES for k in range(5) if ((df.label == c) & (df.fold == k)).sum() == 0] or "none")
    X = np.lib.format.open_memmap(cache_dir(a) / "images_224.npy", mode="w+", dtype=np.uint8,
                                  shape=(len(df), IMG, IMG, 3))
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        for i, im in enumerate(ex.map(load_one, df.file.tolist())):
            X[i] = im
            if (i + 1) % 2000 == 0:
                print(f"  cached {i + 1}/{len(df)}  ({time.time() - t0:.0f}s)")
    X.flush()
    df.to_csv(cache_dir(a) / "meta.csv", index=False)
    print("prep done ->", cache_dir(a))

# ----------------------------------------------------------------------------
# Data, augmentation, models
# ----------------------------------------------------------------------------
class Data:
    def __init__(self, a):
        self.X = np.load(cache_dir(a) / "images_224.npy")          # ~2 GB in RAM
        self.meta = pd.read_csv(cache_dir(a) / "meta.csv")
        self.y = self.meta.y.values.astype(np.int32)
    def idx(self, split=None, fold=None, not_fold=None):
        m = self.meta
        ok = np.ones(len(m), bool)
        if split is not None: ok &= (m.split == split).values
        if fold is not None: ok &= (m.fold == fold).values
        if not_fold is not None: ok &= (m.fold != not_fold).values
        return np.where(ok)[0]

def mean_std(X, idx):
    s = np.zeros(3); ss = np.zeros(3); n = 0
    for i in range(0, len(idx), 512):
        b = X[idx[i:i + 512]].astype(np.float32) / 255.0
        s += b.sum((0, 1, 2)); ss += (b ** 2).sum((0, 1, 2)); n += b.shape[0] * IMG * IMG
    m = s / n
    return m.astype(np.float32), np.sqrt(ss / n - m ** 2).astype(np.float32)

def epoch_indices(y, idx, rng):
    """Training indices for one epoch: every image once, plus random extra copies of
    minority classes up to 70% of the majority class of the same crop (Section 3.4).
    The extras get fresh random augmentation, so they are not identical copies."""
    labels = y[idx]; counts = np.bincount(labels, minlength=NC); parts = [idx]
    for crop in CROPS:
        cls = [i for i, c in enumerate(CLASSES) if CROP_OF[c] == crop]
        target = int(math.ceil(OVERSAMPLE_TO * max(counts[c] for c in cls)))
        for c in cls:
            if 0 < counts[c] < target:
                parts.append(rng.choice(idx[labels == c], target - counts[c], replace=True))
    out = np.concatenate(parts); rng.shuffle(out)
    return out

_AUG = {}
def augment(img):
    """Table 3.2b, applied independently with its own probability. img: float32 [0,1]."""
    import tensorflow as tf
    from tensorflow.keras import layers as L
    if not _AUG:
        _AUG["rot"] = L.RandomRotation(25 / 360.0, fill_mode="reflect", dtype="float32")
        _AUG["zoom"] = L.RandomZoom((-0.2, 0.2), fill_mode="reflect", dtype="float32")
    def maybe(p, fn, x):
        return tf.cond(tf.random.uniform([]) < p, lambda: tf.cast(fn(x), tf.float32), lambda: x)
    img = maybe(0.5, lambda x: _AUG["rot"](x, training=True), img)
    img = maybe(0.5, tf.image.flip_left_right, img)
    img = maybe(0.3, tf.image.flip_up_down, img)
    img = maybe(0.5, lambda x: _AUG["zoom"](x, training=True), img)
    img = maybe(0.5, lambda x: x * tf.random.uniform([], 0.8, 1.2), img)      # brightness +/-20%
    img = maybe(0.5, lambda x: tf.image.random_contrast(x, 0.8, 1.2), img)    # contrast +/-20%
    return tf.clip_by_value(img, 0.0, 1.0)

def make_ds(D, idx, mean, std, train, rng=None):
    import tensorflow as tf
    def gen():
        ids = epoch_indices(D.y, idx, rng) if train else idx
        for i in ids:
            yield D.X[i], D.y[i]
    ds = tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec((IMG, IMG, 3), tf.uint8), tf.TensorSpec((), tf.int32)))
    def fn(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        if train:
            x = augment(x)
        return (x - mean) / std, y     # channel-wise standardisation with TRAIN mean/std
    return ds.map(fn, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_model(name, pretrained=True):
    from tensorflow import keras
    L = keras.layers
    inp = keras.Input((IMG, IMG, 3))
    if name == "custom":                                         # Table 3.3
        x = inp
        for f in (32, 64, 128, 256):
            for _ in range(2):
                x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
                x = L.BatchNormalization()(x)
            x = L.MaxPooling2D(2)(x)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dense(256, activation="relu")(x)
        x = L.Dropout(0.5)(x)
        return keras.Model(inp, L.Dense(NC, activation="softmax", dtype="float32")(x), name="custom_cnn")
    apps = {"vgg16": keras.applications.VGG16, "resnet50": keras.applications.ResNet50,
            "mobilenet": keras.applications.MobileNetV2}
    base = apps[name](include_top=False, weights="imagenet" if pretrained else None, input_shape=(IMG, IMG, 3))
    base.trainable = False
    x = base(inp, training=False)                                # BatchNorm stays in inference mode
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(256, activation="relu")(x)
    return keras.Model(inp, L.Dense(NC, activation="softmax", dtype="float32")(x), name=name)

def unfreeze(model, name):                                       # Table 3.3a, Phase 2
    from tensorflow import keras
    base = [l for l in model.layers if isinstance(l, keras.Model)][0]
    base.trainable = True
    for l in base.layers: l.trainable = False
    if name == "vgg16":
        cand = [l for l in base.layers if isinstance(l, keras.layers.Conv2D)][-4:]
    elif name == "resnet50":
        cand = base.layers[-10:]
    else:
        cand = base.layers[-20:]
    for l in cand:
        if not isinstance(l, keras.layers.BatchNormalization):
            l.trainable = True

def compile_model(model, name, lr):
    from tensorflow import keras
    if name == "custom":
        opt = keras.optimizers.Adam(lr)                           # Table 3.4
    else:
        try: opt = keras.optimizers.AdamW(lr, weight_decay=1e-4)  # Table 3.3a weight decay 1e-4
        except AttributeError: opt = keras.optimizers.Adam(lr)
    model.compile(opt, "sparse_categorical_crossentropy", metrics=["accuracy"])

def setup_tf(a):
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try: tf.config.experimental.set_memory_growth(g, True)
        except Exception: pass
    if not tf.config.list_physical_devices("GPU") and not os.environ.get("LEGUME_ALLOW_CPU") and getattr(a, "cmd", "") in ("cv", "final"):
        sys.exit("ABORT: no GPU visible to TensorFlow (CPU training would take days). Set LEGUME_ALLOW_CPU=1 to force.")
    if tf.config.list_physical_devices("GPU") and not a.no_mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    return tf

def metrics_dict(y, p):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support as prfs
    pm, rm, fm, _ = prfs(y, p, average="macro", zero_division=0)
    _, _, fw, _ = prfs(y, p, average="weighted", zero_division=0)
    return dict(accuracy=float(accuracy_score(y, p)), macro_precision=float(pm), macro_recall=float(rm),
                macro_f1=float(fm), weighted_f1=float(fw))

def predict(model, D, idx, mean, std):
    ds = make_ds(D, idx, mean, std, train=False)
    return model.predict(ds, verbose=0).astype("float32")

def run_training(model_name, D, tr_idx, seed, a, va_idx=None, epochs=None, ckpt=None):
    """va_idx given -> CV run (early stopping on val_loss, best epochs recorded).
    va_idx None -> final run on the whole dev pool for a fixed number of epochs."""
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    if a.limit:
        tr_idx = np.random.RandomState(seed).choice(tr_idx, min(a.limit, len(tr_idx)), replace=False)
        if va_idx is not None:
            va_idx = np.random.RandomState(seed).choice(va_idx, min(a.limit // 2, len(va_idx)), replace=False)
    mean, std = mean_std(D.X, tr_idx)
    rng = np.random.RandomState(seed)
    tr = make_ds(D, tr_idx, mean, std, True, rng)
    va = make_ds(D, va_idx, mean, std, False) if va_idx is not None else None
    cap = (lambda n: min(n, a.max_epochs)) if a.max_epochs else (lambda n: n)
    model = build_model(model_name, pretrained=not a.no_pretrained)
    best = {}
    def cbs(es_patience, lr_patience, phase):
        c = []
        if va is not None:
            c += [keras.callbacks.EarlyStopping("val_loss", patience=es_patience, restore_best_weights=True),
                  keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=lr_patience, min_lr=1e-6)]
            if ckpt:   # checkpoint every time validation improves (Section 3.10.1)
                c.append(keras.callbacks.ModelCheckpoint(f"{ckpt}_{phase}.weights.h5", monitor="val_loss",
                         save_best_only=True, save_weights_only=True))
        else:
            c += [keras.callbacks.ReduceLROnPlateau("loss", factor=0.5, patience=lr_patience, min_lr=1e-6)]
        return c
    def fit(n_epochs, es, lrp, phase):
        h = model.fit(tr, epochs=cap(n_epochs), validation_data=va, callbacks=cbs(es, lrp, phase), verbose=2)
        if va is not None:
            best[phase] = int(np.argmin(h.history["val_loss"])) + 1
    if model_name == "custom":
        compile_model(model, "custom", 1e-3)
        fit(100 if va is not None else epochs["main"], 10, 4, "main")
    else:
        compile_model(model, model_name, 1e-3)
        fit(50 if va is not None else epochs["p1"], 8, 3, "p1")
        unfreeze(model, model_name)
        compile_model(model, model_name, 1e-5)
        fit(50 if va is not None else epochs["p2"], 8, 3, "p2")
    return model, mean, std, best

# ----------------------------------------------------------------------------
# cv / select / final
# ----------------------------------------------------------------------------
def pick(arg, allv, cast=str):
    return allv if arg == "all" else [cast(x) for x in arg.split(",")]

def cmd_cv(a):
    setup_tf(a); D = Data(a); out = res_dir(a, "cv")
    for m in pick(a.models, MODELS):
        for k in pick(a.folds, range(5), int):
            f = out / f"{m}_fold{k}.json"
            if f.exists() and not a.force:
                print("skip", f.name); continue
            t0 = time.time()
            tr, va = D.idx("dev", not_fold=k), D.idx("dev", fold=k)
            print(f"\n=== CV {m} fold {k}: train {len(tr)} val {len(va)}")
            ck = str(wdir(a) / "ckpt" / f"cv_{m}_fold{k}"); Path(ck).parent.mkdir(parents=True, exist_ok=True)
            model, mean, std, best = run_training(m, D, tr, SPLIT_SEED + k, a, va_idx=va, ckpt=ck)
            if a.limit: va = va[: a.limit // 2]
            pr = predict(model, D, va, mean, std)
            r = dict(model=m, fold=k, n_train=int(len(tr)), n_val=int(len(va)), best_epochs=best,
                     minutes=round((time.time() - t0) / 60, 1), **metrics_dict(D.y[va], pr.argmax(1)))
            json.dump(r, open(f, "w"), indent=1); print(r)
            if not a.keep_ckpt:
                for p in Path(ck).parent.glob(f"cv_{m}_fold{k}_*"): p.unlink()

def cmd_select(a):
    rows = [json.load(open(f)) for f in sorted(res_dir(a, "cv").glob("*.json"))]
    if not rows: sys.exit("no CV results yet")
    df = pd.DataFrame(rows)
    s = df.groupby("model").agg(folds=("fold", "count"), acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).reset_index()
    s = s.sort_values(["macro_f1_mean", "acc_mean"], ascending=False)
    s.to_csv(res_dir(a, "report") / "cv_summary.csv", index=False)
    print(s.to_string(index=False))
    if (s.folds < 5).any():
        print("\nWARNING: some models have fewer than 5 folds, selection is provisional.")
    json.dump(dict(selected=s.iloc[0].model, rule="highest mean CV macro-F1 (tie: accuracy), CV data only",
                   table=s.to_dict("records")), open(res_dir(a, "report") / "selected.json", "w"), indent=1)
    print("\nSelected model (Stage 3):", s.iloc[0].model)

DEFAULT_EPOCHS = dict(custom=dict(main=40), vgg16=dict(p1=12, p2=12), resnet50=dict(p1=12, p2=12),
                      mobilenet=dict(p1=12, p2=12))
def final_epochs(a, m):
    fs = sorted(res_dir(a, "cv").glob(f"{m}_fold*.json"))
    if len(fs) == 5:
        be = [json.load(open(f))["best_epochs"] for f in fs]
        return {k: max(1, int(round(np.mean([b[k] for b in be])))) for k in be[0]}, "mean best epoch over 5 CV folds"
    print(f"WARNING: CV for {m} incomplete, using default epochs {DEFAULT_EPOCHS[m]}")
    return DEFAULT_EPOCHS[m], "default (CV incomplete)"

def cmd_final(a):
    setup_tf(a); D = Data(a); out = res_dir(a, "final")
    dev, test = D.idx("dev"), D.idx("test")
    if a.limit: test = test[::max(1, len(test) // a.limit)]
    for m in pick(a.models, MODELS):
        ep, src = final_epochs(a, m)
        for s in pick(a.seeds, SEEDS, int):
            f = out / f"{m}_seed{s}.json"
            if f.exists() and not a.force:
                print("skip", f.name); continue
            t0 = time.time(); print(f"\n=== FINAL {m} seed {s}: train {len(dev)} test {len(test)} epochs {ep}")
            model, mean, std, _ = run_training(m, D, dev, s, a, epochs=ep)
            wd = wdir(a) / "ckpt"; wd.mkdir(parents=True, exist_ok=True)
            if a.keep_ckpt: model.save_weights(str(wd / f"final_{m}_seed{s}.weights.h5"))
            pr = predict(model, D, test, mean, std)       # the one and only test evaluation for this run
            np.savez_compressed(out / f"{m}_seed{s}.npz", idx=test, y_true=D.y[test], y_pred=pr.argmax(1), proba=pr)
            r = dict(model=m, seed=s, n_train=int(len(dev)), n_test=int(len(test)), epochs=ep, epochs_source=src,
                     minutes=round((time.time() - t0) / 60, 1), **metrics_dict(D.y[test], pr.argmax(1)))
            json.dump(r, open(f, "w"), indent=1); print(r)

# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def ms(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0

def cmd_report(a):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prfs
    from scipy.stats import chi2 as chi2d, binomtest
    fin = res_dir(a, "final"); rep = res_dir(a, "report")
    runs = {}
    for m in MODELS:
        for s in SEEDS:
            f = fin / f"{m}_seed{s}.npz"
            if f.exists(): runs[(m, s)] = np.load(f)
    if not runs: sys.exit("no final runs yet")
    have = {m: sorted(s for (mm, s) in runs if mm == m) for m in MODELS}
    print("seeds available:", have)
    # overall
    rows = []
    for m in MODELS:
        if not have[m]: continue
        ms_ = [metrics_dict(runs[(m, s)]["y_true"], runs[(m, s)]["y_pred"]) for s in have[m]]
        row = dict(model=m, n_seeds=len(have[m]))
        for k in ms_[0]:
            mu, sd = ms([x[k] for x in ms_]); row[k + "_mean"] = mu; row[k + "_sd"] = sd
            row[k] = f"{mu*100:.2f} ± {sd*100:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(rep / "table_overall_mean_sd.csv", index=False)
    # per class and per crop
    pc, pk = [], []
    for m in MODELS:
        if not have[m]: continue
        per = []
        for s in have[m]:
            y, p = runs[(m, s)]["y_true"], runs[(m, s)]["y_pred"]
            P, R, F, N = prfs(y, p, labels=list(range(NC)), zero_division=0)
            per.append((P, R, F, N))
        for i, c in enumerate(CLASSES):
            r = dict(model=m, cls=c, crop=CROP_OF[c], n_test=int(per[0][3][i]))
            for j, nm in enumerate(["precision", "recall", "f1"]):
                mu, sd = ms([x[j][i] for x in per]); r[nm] = f"{mu*100:.2f} ± {sd*100:.2f}"
            pc.append(r)
        for crop in CROPS:
            labs = [i for i, c in enumerate(CLASSES) if CROP_OF[c] == crop]
            vals = []
            for s in have[m]:
                y, p = runs[(m, s)]["y_true"], runs[(m, s)]["y_pred"]; k = np.isin(y, labs)
                P, R, F, _ = prfs(y[k], p[k], labels=labs, average="macro", zero_division=0)
                vals.append(((y[k] == p[k]).mean(), P, R, F))
            r = dict(model=m, crop=crop, n_test=int(k.sum()))
            for j, nm in enumerate(["accuracy", "macro_precision", "macro_recall", "macro_f1"]):
                mu, sd = ms([v[j] for v in vals]); r[nm] = f"{mu*100:.2f} ± {sd*100:.2f}"
            pk.append(r)
    pd.DataFrame(pc).to_csv(rep / "table_per_class_mean_sd.csv", index=False)
    pd.DataFrame(pk).to_csv(rep / "table_per_crop_mean_sd.csv", index=False)
    # confusion matrices (seed 42, else first available seed)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for m in MODELS:
        if not have[m]: continue
        s = 42 if 42 in have[m] else have[m][0]
        cm = confusion_matrix(runs[(m, s)]["y_true"], runs[(m, s)]["y_pred"], labels=list(range(NC)))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(rep / f"confusion_{m}_seed{s}.csv")
        cn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(cn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(NC)); ax.set_xticklabels(CLASSES, rotation=90, fontsize=7)
        ax.set_yticks(range(NC)); ax.set_yticklabels(CLASSES, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{m}, seed {s} (row-normalised)")
        for i in range(NC):
            for j in range(NC):
                if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                                     color="white" if cn[i, j] > 0.5 else "black")
        fig.colorbar(im); fig.tight_layout(); fig.savefig(rep / f"confusion_{m}_seed{s}.png", dpi=200); plt.close(fig)
    # McNemar: custom CNN vs each baseline, same test images, per seed
    mc = []
    for base in ["vgg16", "resnet50", "mobilenet"]:
        for s in SEEDS:
            if ("custom", s) not in runs or (base, s) not in runs: continue
            A, B = runs[("custom", s)], runs[(base, s)]
            assert (A["idx"] == B["idx"]).all()
            ca, cb = A["y_pred"] == A["y_true"], B["y_pred"] == B["y_true"]
            n11, n10, n01, n00 = int((ca & cb).sum()), int((ca & ~cb).sum()), int((~ca & cb).sum()), int((~ca & ~cb).sum())
            d = n10 + n01
            chi = (abs(n10 - n01) - 1) ** 2 / d if d else 0.0
            p_chi = float(chi2d.sf(chi, 1)) if d else 1.0
            p_ex = float(binomtest(min(n10, n01), d, 0.5).pvalue) if d else 1.0
            sig = p_chi < ALPHA_ADJ
            who = "custom CNN" if n10 > n01 else ("the baseline" if n01 > n10 else "neither")
            mc.append(dict(baseline=base, seed=s, both_correct=n11, custom_only=n10, baseline_only=n01, both_wrong=n00,
                           chi2_cc=round(chi, 4), p_chi2=p_chi, p_exact=p_ex, alpha_bonferroni=round(ALPHA_ADJ, 4),
                           significant=sig, favours=who,
                           interpretation=(f"{'Significant' if sig else 'Not significant'} at alpha={ALPHA_ADJ:.4f}; "
                                           f"more errors fixed by {who}" if n10 != n01 else "No difference in paired errors.")))
    pd.DataFrame(mc).to_csv(rep / "table_mcnemar.csv", index=False)
    # short markdown summary
    L = ["# Results summary (generated)", "", "Mean ± SD (sample SD, n-1) over seeds, on the held-out test set.", ""]
    L.append(pd.DataFrame(rows)[["model", "n_seeds", "accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]]
             .to_markdown(index=False))
    if mc:
        L += ["", "## McNemar, custom CNN vs baseline (Bonferroni alpha = 0.0167)", ""]
        L.append(pd.DataFrame(mc)[["baseline", "seed", "both_correct", "custom_only", "baseline_only", "both_wrong",
                                    "chi2_cc", "p_chi2", "p_exact", "significant", "favours"]].to_markdown(index=False))
    (rep / "report.md").write_text("\n".join(L))
    env = dict(python=platform.python_version(), platform=platform.platform())
    try:
        import tensorflow as tf, cv2, PIL, sklearn
        env.update(tensorflow=tf.__version__, opencv=cv2.__version__, pillow=PIL.__version__, numpy=np.__version__,
                   sklearn=sklearn.__version__, gpus=[g.name for g in tf.config.list_physical_devices("GPU")])
        try:
            import subprocess
            env["gpu_name"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip()
        except Exception: pass
    except Exception: pass
    json.dump(env, open(rep / "environment.json", "w"), indent=1)
    print("\n".join(L)); print("\nfiles in", rep)

# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--work", default="work", help="output folder (default ./work, on Kaggle use /kaggle/working/work)")
        p.add_argument("--no_pretrained", action="store_true", help="debug only: random init instead of ImageNet")
        p.add_argument("--no_mixed", action="store_true", help="disable mixed precision")
        p.add_argument("--limit", type=int, default=0, help="debug only: cap training images per run")
        p.add_argument("--max_epochs", type=int, default=0, help="debug only: cap epochs per phase")
        p.add_argument("--keep_ckpt", action="store_true")
        p.add_argument("--force", action="store_true", help="re-run even if a result file exists")
    p = sub.add_parser("prep"); common(p)
    p.add_argument("--audit_dir", required=True, help="folder with the *_cluster_assignments.csv files")
    p.add_argument("--bean_dir", required=True); p.add_argument("--groundnut_dir", required=True)
    p.add_argument("--soybean_dir", required=True)
    p.add_argument("--threads", type=int, default=8); p.add_argument("--skip_check", action="store_true")
    p = sub.add_parser("cv"); common(p)
    p.add_argument("--models", default="all"); p.add_argument("--folds", default="all")
    p = sub.add_parser("select"); common(p)
    p = sub.add_parser("final"); common(p)
    p.add_argument("--models", default="all"); p.add_argument("--seeds", default="all")
    p = sub.add_parser("report"); common(p)
    a = ap.parse_args()
    {"prep": cmd_prep, "cv": cmd_cv, "select": cmd_select, "final": cmd_final, "report": cmd_report}[a.cmd](a)

if __name__ == "__main__":
    main()
