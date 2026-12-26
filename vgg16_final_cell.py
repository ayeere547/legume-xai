import os, subprocess, glob, sys, zipfile, json
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "NO GPU. Do not continue: Session > Stop, then start again."

CODE = "/kaggle/input/datasets/amosalale/legume-code"
assert os.path.exists(CODE + "/legume_experiments.py"), "code file not found at " + CODE
W = "/kaggle/working/work"
S = CODE + "/legume_experiments.py"
BEAN = "/kaggle/input/datasets/amosalale/bean-leaves-original"
GN   = "/kaggle/input/datasets/warcoder/groundnut-plant-leaf-data"

SOY = None
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    if any(d.lower().startswith("sudden death") for d in dirs):
        SOY = root; break
print("SOY =", SOY)
assert SOY, "SOYBEAN DATASET NOT ATTACHED"

# the five VGG16 CV results from your first run (the final step reads the best epochs from these)
CV = {"vgg16_fold0.json": {"model": "vgg16", "fold": 0, "n_train": 9198, "n_val": 2300, "best_epochs": {"p1": 46, "p2": 19}, "minutes": 57.3, "accuracy": 0.9526086956521739, "macro_precision": 0.9509055954167226, "macro_recall": 0.957220868626505, "macro_f1": 0.9531084144293243, "weighted_f1": 0.952520217106396}, "vgg16_fold1.json": {"model": "vgg16", "fold": 1, "n_train": 9198, "n_val": 2300, "best_epochs": {"p1": 47, "p2": 7}, "minutes": 48.3, "accuracy": 0.938695652173913, "macro_precision": 0.9269605350414837, "macro_recall": 0.9342068368501996, "macro_f1": 0.928715922221811, "weighted_f1": 0.938671992718127}, "vgg16_fold2.json": {"model": "vgg16", "fold": 2, "n_train": 9199, "n_val": 2299, "best_epochs": {"p1": 49, "p2": 31}, "minutes": 67.1, "accuracy": 0.9534580252283602, "macro_precision": 0.9671338346890223, "macro_recall": 0.9656679694659863, "macro_f1": 0.9662809580714754, "weighted_f1": 0.9536182263041849}, "vgg16_fold3.json": {"model": "vgg16", "fold": 3, "n_train": 9198, "n_val": 2300, "best_epochs": {"p1": 50, "p2": 29}, "minutes": 64.5, "accuracy": 0.9556521739130435, "macro_precision": 0.95500661121815, "macro_recall": 0.963498678502506, "macro_f1": 0.9585608068579236, "weighted_f1": 0.9558084952698077}, "vgg16_fold4.json": {"model": "vgg16", "fold": 4, "n_train": 9199, "n_val": 2299, "best_epochs": {"p1": 49, "p2": 22}, "minutes": 58.0, "accuracy": 0.9543279686820356, "macro_precision": 0.965166495995996, "macro_recall": 0.9590834513248784, "macro_f1": 0.9619201820535056, "weighted_f1": 0.9543573369403836}}
os.makedirs(W + "/results/cv", exist_ok=True)
for name, row in CV.items():
    json.dump(row, open(W + "/results/cv/" + name, "w"))
print("CV files restored:", sorted(os.listdir(W + "/results/cv")))

def run(args):
    r = subprocess.run([sys.executable, S] + args, text=True)
    assert r.returncode == 0, "step failed: " + " ".join(args[:2])

run(["prep","--work",W,"--audit_dir",CODE,"--bean_dir",BEAN,"--groundnut_dir",GN,"--soybean_dir",SOY])
run(["final","--work",W,"--models","vgg16","--seeds","42,52,62,72,82"])

with zipfile.ZipFile("/kaggle/working/results_vgg16_final.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(W+"/results/final/**/*", recursive=True):
        if os.path.isfile(f): z.write(f, os.path.relpath(f, W))
print("DONE")
