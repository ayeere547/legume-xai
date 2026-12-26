import os, subprocess, glob, sys, zipfile, json
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "NO GPU. Do not continue: Session > Stop, then start again."

# LIME is not preinstalled: install it first so a missing internet connection fails now, not after an hour
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lime"], text=True)
import lime
print("lime", getattr(lime, "__version__", "ok"))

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

EXPLAIN_PY = r'''#!/usr/bin/env python3
"""Section 3.7.1 / 3.9 explainability evaluation for the custom CNN.

  sample   build the annotation tool (annotate.html) for the stratified sample
  run      Grad-CAM + LIME for the sample: deletion/insertion faithfulness, stability under
           small perturbations, and the maps needed for the IoU check against annotations

Needs the work folder made by `legume_experiments.py prep` and the weights saved by
`legume_experiments.py final --models custom --seeds 42 --keep_ckpt`.
IoU against the hand-drawn regions is computed afterwards from maps.npz (no GPU needed).
"""
import argparse, base64, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legume_experiments as L

IMG = L.IMG
TOP_FRAC = 0.25          # Grad-CAM binarisation: top 25% of activation values (Section 3.9)
STEPS = np.linspace(0, 1, 11)   # 10% area steps (Section 3.7.1)
NOISE_SD, ROT_DEG, BRIGHT = 0.02, 5.0, 0.10


# ----------------------------------------------------------------------------
def load_sample(path):
    s = json.load(open(path))
    return pd.DataFrame(s["items"])          # columns: idx, y, label, crop


def png_b64(rgb):
    import cv2
    ok, buf = cv2.imencode(".png", rgb[:, :, ::-1])
    return base64.b64encode(buf.tobytes()).decode()


def cmd_sample(a):
    D = L.Data(a); S = load_sample(a.sample)
    assert (D.meta.split.values[S.idx.values] == "test").all(), "sample contains non-test images"
    assert (D.y[S.idx.values] == S.y.values).all(), "labels differ from the sample file: wrong data or split"
    items = []
    for _, r in S.iterrows():
        items.append(dict(idx=int(r.idx), label=r.label, crop=r.crop, img=png_b64(D.X[int(r.idx)])))
    html = ANNOTATE_HTML.replace("__ITEMS__", json.dumps(items))
    out = Path(a.work) / "explain"; out.mkdir(parents=True, exist_ok=True)
    (out / "annotate.html").write_text(html, encoding="utf-8")
    S.to_csv(out / "sample.csv", index=False)
    print("annotation tool ->", out / "annotate.html", f"({len(items)} images)")


# ----------------------------------------------------------------------------
# model, Grad-CAM, LIME
# ----------------------------------------------------------------------------
class Explainer:
    def __init__(self, a, D, seed):
        import tensorflow as tf
        from tensorflow import keras
        tf.keras.mixed_precision.set_global_policy("float32")
        self.tf, self.keras = tf, keras
        dev = D.idx("dev")
        self.mean, self.std = L.mean_std(D.X, dev)     # identical to the training statistics
        self.model = L.build_model("custom", pretrained=False)
        w = Path(a.work) / "ckpt" / f"final_custom_seed{seed}.weights.h5"
        self.model.load_weights(str(w))
        pools = [i for i, l in enumerate(self.model.layers) if isinstance(l, keras.layers.MaxPooling2D)]
        fmap = self.model.layers[pools[-1] - 1]        # last conv block output, before the last pooling
        self.last = self.model.layers[-1]               # softmax Dense
        self.fm = keras.Model(self.model.inputs, [fmap.output, self.model.layers[-2].output])
        self.fmap_shape = fmap.output.shape

    def probs(self, x01, bs=256):
        """x01: (N,224,224,3) in [0,1]."""
        x = ((np.asarray(x01, np.float32) - self.mean) / self.std).astype("float32")
        return self.model.predict(x, batch_size=bs, verbose=0)

    def gradcam(self, img01, cls):
        """Grad-CAM on the class logit (pre-softmax, so saturated probabilities do not kill the gradient)."""
        tf = self.tf
        x = tf.constant(((img01 - self.mean) / self.std)[None].astype("float32"))
        with tf.GradientTape() as tape:
            fm, h = self.fm(x, training=False)
            tape.watch(fm)
            logit = tf.matmul(h, self.last.kernel)[:, cls] + self.last.bias[cls]
        g = tape.gradient(logit, fm)
        w = tf.reduce_mean(g, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(fm * w[:, None, None, :], axis=-1))[0].numpy()
        import cv2
        cam = cv2.resize(cam, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        m = cam.max()
        return (cam / m).astype("float32") if m > 0 else cam.astype("float32")

    def lime(self, img01, cls, seed=0, n=1000):
        from lime import lime_image
        from lime.wrappers.scikit_image import SegmentationAlgorithm
        ex = lime_image.LimeImageExplainer(random_state=seed)
        seg = SegmentationAlgorithm("quickshift", kernel_size=4, max_dist=200, ratio=0.2, random_seed=seed)
        kw = dict(labels=(cls,), top_labels=None, hide_color=None, num_samples=n, segmentation_fn=seg, batch_size=128)
        try:
            e = ex.explain_instance(img01.astype("double"), lambda x: self.probs(x), progress_bar=False, **kw)
        except TypeError:                                  # older lime versions have no progress_bar argument
            e = ex.explain_instance(img01.astype("double"), lambda x: self.probs(x), **kw)
        imp = np.zeros(e.segments.shape, np.float32)
        for sid, wgt in e.local_exp[cls]:
            imp[e.segments == sid] = wgt
        return imp


def topk_mask(cam, frac=TOP_FRAC):
    if cam.max() <= 0: return np.zeros(cam.shape, bool)
    thr = np.quantile(cam, 1 - frac)
    return (cam >= thr) & (cam > 0)

def lime_mask(imp):
    return imp > 0

def iou(A, B):
    u = (A | B).sum()
    return float("nan") if u == 0 else float((A & B).sum() / u)


def auc(y):
    return float(np.trapezoid(y, STEPS)) if hasattr(np, "trapezoid") else float(np.trapz(y, STEPS))


def curves(E, img, imp, cls, rng, n_rand=0):
    """Deletion and insertion curves for a pixel-importance map; returns (del_probs, ins_probs)."""
    N = IMG * IMG
    base = np.broadcast_to(E.mean, img.shape).astype("float32")
    order = np.argsort(-(imp.ravel().astype(np.float64) + 1e-9 * rng.rand(N)), kind="stable")
    d_b, i_b = [], []
    for f in STEPS:
        k = int(round(f * N)); sel = order[:k]
        d = img.reshape(N, 3).copy(); d[sel] = E.mean; d_b.append(d.reshape(img.shape))
        i = base.reshape(N, 3).copy(); i[sel] = img.reshape(N, 3)[sel]; i_b.append(i.reshape(img.shape))
    p = E.probs(np.stack(d_b + i_b))[:, cls]
    return p[:len(STEPS)], p[len(STEPS):]


def perturbations(img, rng):
    import cv2
    out = {}
    out["noise"] = (np.clip(img + rng.normal(0, NOISE_SD, img.shape), 0, 1).astype("float32"), None)
    ang = ROT_DEG * rng.choice([-1, 1])
    M = cv2.getRotationMatrix2D((IMG / 2, IMG / 2), ang, 1.0)
    out["rotation"] = (cv2.warpAffine(img, M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), M)
    out["brightness"] = (np.clip(img * (1 + BRIGHT * rng.choice([-1, 1])), 0, 1).astype("float32"), None)
    return out


def warp(m, M):
    import cv2
    return cv2.warpAffine(m.astype("float32"), M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def cmd_run(a):
    L.setup_tf(argparse.Namespace(no_mixed=True, cmd="explain"))
    D = L.Data(a); S = load_sample(a.sample)
    assert (D.y[S.idx.values] == S.y.values).all(), "sample file does not match the cached data"
    E = Explainer(a, D, a.seed)
    out = Path(a.work) / "explain"; out.mkdir(parents=True, exist_ok=True)
    test = D.idx("test")
    # sanity: the float32 re-evaluation must agree with the saved test predictions of the retrained model
    saved = np.load(Path(a.work) / "results" / "final" / f"custom_seed{a.seed}.npz")
    pr = np.concatenate([E.probs(D.X[test[i:i + 256]].astype("float32") / 255.0) for i in range(0, len(test), 256)])
    agree = float((pr.argmax(1) == saved["y_pred"]).mean()); acc = float((pr.argmax(1) == D.y[test]).mean())
    print(f"float32 re-evaluation: agreement with saved predictions {agree:.4f}, test accuracy {acc:.4f}")
    rows, maps = [], dict(idx=[], img=[], gc=[], lime=[], pred=[])
    t0 = time.time()
    for n, r in enumerate(S.itertuples()):
        i = int(r.idx); img = D.X[i].astype("float32") / 255.0
        p0 = E.probs(img[None])[0]; cls = int(p0.argmax()); rng = np.random.RandomState(i)
        gc = E.gradcam(img, cls); lm = E.lime(img, cls, seed=0, n=a.lime_samples)
        row = dict(idx=i, crop=r.crop, label=r.label, y=int(r.y), pred=cls, correct=int(cls == r.y), conf=float(p0[cls]))
        for name, imp in (("gradcam", gc), ("lime", lm)):
            d, ins = curves(E, img, imp, cls, rng)
            row.update({f"{name}_del_auc": auc(d), f"{name}_ins_auc": auc(ins), f"{name}_drop50": float(d[0] - d[5])})
        rd, ri = [], []
        for _ in range(5):                                   # random-order reference, same procedure
            d, ins = curves(E, img, rng.rand(IMG, IMG), cls, rng); rd.append(auc(d)); ri.append(auc(ins))
        row.update(random_del_auc=float(np.mean(rd)), random_ins_auc=float(np.mean(ri)))
        # consistency: explanations for the perturbed image against the unperturbed one
        base_gc, base_lm = topk_mask(gc), lime_mask(lm)
        for pname, (pim, M) in perturbations(img, rng).items():
            pp = E.probs(pim[None])[0]
            row[f"{pname}_pred_same"] = int(pp.argmax() == cls)
            g2 = E.gradcam(pim, cls); l2 = E.lime(pim, cls, seed=0, n=a.lime_samples)
            if M is not None:                                # rotation: compare with the rotated original map
                bg, bl = topk_mask(warp(gc, M)), lime_mask(warp(lm, M))
            else:
                bg, bl = base_gc, base_lm
            row[f"gradcam_stab_{pname}"] = iou(bg, topk_mask(g2)); row[f"lime_stab_{pname}"] = iou(bl, lime_mask(l2))
        l_re = E.lime(img, cls, seed=1, n=a.lime_samples)    # LIME's own sampling variability
        row["lime_stab_reseed"] = iou(base_lm, lime_mask(l_re))
        rows.append(row)
        maps["idx"].append(i); maps["img"].append((img * 255).round().astype("uint8"))
        maps["gc"].append(gc.astype("float16")); maps["lime"].append(lm.astype("float16")); maps["pred"].append(cls)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(S)} images done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "per_image.csv", index=False)
    np.savez_compressed(out / "maps.npz", **{k: np.array(v) for k, v in maps.items()})
    # a few misclassified test images, explained the same way (qualitative review, Section 3.9)
    wrong = test[pr.argmax(1) != D.y[test]]
    conf = pr[np.arange(len(test)), pr.argmax(1)][pr.argmax(1) != D.y[test]]
    pick = wrong[np.argsort(-conf)][:a.n_errors]
    err = dict(idx=[], img=[], gc=[], lime=[], pred=[], true=[], conf=[])
    for i in pick:
        img = D.X[i].astype("float32") / 255.0; p0 = E.probs(img[None])[0]; cls = int(p0.argmax())
        err["idx"].append(int(i)); err["img"].append(D.X[i]); err["gc"].append(E.gradcam(img, cls).astype("float16"))
        err["lime"].append(E.lime(img, cls, seed=0, n=a.lime_samples).astype("float16"))
        err["pred"].append(cls); err["true"].append(int(D.y[i])); err["conf"].append(float(p0[cls]))
    np.savez_compressed(out / "errors.npz", **{k: np.array(v) for k, v in err.items()})
    json.dump(dict(float32_agreement=agree, float32_test_accuracy=acc, n_sample=len(df),
                   n_sample_correct_now=int(df.correct.sum()), lime_samples=a.lime_samples, seed=a.seed,
                   minutes=round((time.time() - t0) / 60, 1)), open(out / "run_info.json", "w"), indent=1)
    summary(df, out)


def summary(df, out):
    cols = [c for c in df.columns if c.endswith(("_auc", "_drop50")) or "_stab_" in c or c.endswith("_pred_same")]
    lines = ["# Explainability summary (generated)", "", f"{len(df)} sampled test images.", ""]
    for crop in ["Overall", "Soybean", "Groundnut", "Bean"]:
        g = df if crop == "Overall" else df[df.crop == crop]
        lines += [f"## {crop} (n = {len(g)})", "", "| measure | mean | SD |", "|---|---|---|"]
        for c in cols:
            lines.append(f"| {c} | {g[c].mean():.4f} | {g[c].std(ddof=1):.4f} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:40]))


# ----------------------------------------------------------------------------
ANNOTATE_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Lesion annotation</title>
<style>
body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}
#bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
button{padding:6px 12px;font-size:14px;cursor:pointer}
canvas{border:2px solid #333;background:#fff;cursor:crosshair;max-width:100%}
#info{font-size:16px;margin:6px 0}.ok{color:#080}.no{color:#b00}
</style></head><body>
<h3>Mark the visible lesion / symptomatic area</h3>
<p>Drag with the mouse to draw a box around the symptomatic area. Use several boxes if the symptoms are in separate places.
For symptoms that cover the whole leaf, box the whole leaf. Boxes save automatically in this browser.
Keys: &larr; &rarr; move, U undo, C clear.</p>
<div id="bar">
 Rater name: <input id="rater" size="12" placeholder="e.g. norbert">
 <button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button>
 <button onclick="undo()">Undo box (U)</button><button onclick="clr()">Clear (C)</button>
 <button onclick="exportJ()">Export JSON</button>
 <button onclick="document.getElementById('imp').click()">Import JSON</button>
 <input type="file" id="imp" style="display:none" accept=".json" onchange="importJ(event)">
 <button onclick="jumpMissing()">Go to next unmarked</button>
</div>
<div id="info"></div><canvas id="cv" width="672" height="672"></canvas>
<script>
const ITEMS=__ITEMS__;
const KEY="lesion_annotations_v1";
let A={}; try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){A={}}
let k=0,drag=null; const cv=document.getElementById("cv"),ctx=cv.getContext("2d"),S=3;
const imgs=ITEMS.map(it=>{const i=new Image();i.src="data:image/png;base64,"+it.img;i.onload=draw;return i});
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}}
function boxes(){return A[ITEMS[k].idx]||[]}
function draw(){
 const it=ITEMS[k];ctx.clearRect(0,0,672,672);ctx.imageSmoothingEnabled=false;
 if(imgs[k].complete)ctx.drawImage(imgs[k],0,0,672,672);
 ctx.lineWidth=2;ctx.strokeStyle="#ff2d2d";ctx.fillStyle="rgba(255,45,45,0.12)";
 boxes().forEach(b=>{ctx.fillRect(b[0]*S,b[1]*S,(b[2]-b[0])*S,(b[3]-b[1])*S);ctx.strokeRect(b[0]*S,b[1]*S,(b[2]-b[0])*S,(b[3]-b[1])*S)});
 if(drag){ctx.strokeStyle="#0050ff";ctx.strokeRect(drag.x0,drag.y0,drag.x1-drag.x0,drag.y1-drag.y0)}
 const done=ITEMS.filter(x=>(A[x.idx]||[]).length>0).length;
 document.getElementById("info").innerHTML="Image "+(k+1)+" / "+ITEMS.length+" &nbsp; <b>"+it.crop+" &ndash; "+it.label.split("_").slice(1).join(" ")+"</b> &nbsp; boxes: "+boxes().length+" &nbsp; <span class='"+(done==ITEMS.length?"ok":"no")+"'>marked "+done+" / "+ITEMS.length+"</span>";
}
function pos(e){const r=cv.getBoundingClientRect();return[(e.clientX-r.left)*672/r.width,(e.clientY-r.top)*672/r.height]}
cv.onmousedown=e=>{const[x,y]=pos(e);drag={x0:x,y0:y,x1:x,y1:y}};
cv.onmousemove=e=>{if(drag){const[x,y]=pos(e);drag.x1=x;drag.y1=y;draw()}};
window.onmouseup=e=>{if(!drag)return;const d=drag;drag=null;
 const x0=Math.min(d.x0,d.x1)/S,x1=Math.max(d.x0,d.x1)/S,y0=Math.min(d.y0,d.y1)/S,y1=Math.max(d.y0,d.y1)/S;
 if(x1-x0>3&&y1-y0>3){const id=ITEMS[k].idx;(A[id]=A[id]||[]).push([x0,y0,x1,y1].map(v=>Math.max(0,Math.min(224,Math.round(v*10)/10))));save()}draw()};
function go(d){k=Math.max(0,Math.min(ITEMS.length-1,k+d));draw()}
function undo(){const id=ITEMS[k].idx;if(A[id]){A[id].pop();save();draw()}}
function clr(){delete A[ITEMS[k].idx];save();draw()}
function jumpMissing(){for(let j=1;j<=ITEMS.length;j++){const q=(k+j)%ITEMS.length;if(!(A[ITEMS[q].idx]||[]).length){k=q;draw();return}}alert("All images are marked.")}
document.onkeydown=e=>{if(e.target.tagName=="INPUT")return;if(e.key=="ArrowRight")go(1);else if(e.key=="ArrowLeft")go(-1);else if(e.key=="u"||e.key=="U")undo();else if(e.key=="c"||e.key=="C")clr()};
function exportJ(){const miss=ITEMS.filter(x=>!(A[x.idx]||[]).length).length;
 if(miss&&!confirm(miss+" images have no box yet. Export anyway?"))return;
 const rater=document.getElementById("rater").value||"rater";
 const blob=new Blob([JSON.stringify({rater:rater,image_size:224,annotations:A},null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="annotations_"+rater+".json";a.click()}
function importJ(ev){const f=ev.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{try{const j=JSON.parse(r.result);A=j.annotations||{};save();draw()}catch(e){alert("Could not read that file")}};r.readAsText(f)}
draw();
</script></body></html>"""


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "run"):
        q = sub.add_parser(name)
        q.add_argument("--work", required=True); q.add_argument("--sample", required=True)
        q.add_argument("--seed", type=int, default=42)
        if name == "run":
            q.add_argument("--lime_samples", type=int, default=1000)
            q.add_argument("--n_errors", type=int, default=6)
    a = p.parse_args()
    {"sample": cmd_sample, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
'''
SAMPLE_JSON = r'''{"note": "stratified sample, correct under original seed-42 run, rng seed 2026", "items": [{"idx": 13440, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13479, "y": 1, "label": "Soybean_BrownSpot", "crop": "Soybean"}, {"idx": 13523, "y": 2, "label": "Soybean_PowderyMildew", "crop": "Soybean"}, {"idx": 13213, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13409, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13446, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13498, "y": 1, "label": "Soybean_BrownSpot", "crop": "Soybean"}, {"idx": 13509, "y": 2, "label": "Soybean_PowderyMildew", "crop": "Soybean"}, {"idx": 13227, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13371, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13432, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13480, "y": 1, "label": "Soybean_BrownSpot", "crop": "Soybean"}, {"idx": 13527, "y": 2, "label": "Soybean_PowderyMildew", "crop": "Soybean"}, {"idx": 13291, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13321, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13474, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13490, "y": 1, "label": "Soybean_BrownSpot", "crop": "Soybean"}, {"idx": 13279, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13368, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13450, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13207, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13366, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13469, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13255, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13344, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13462, "y": 0, "label": "Soybean_BacterialBlight", "crop": "Soybean"}, {"idx": 13233, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13369, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 13290, "y": 3, "label": "Soybean_SuddenDeathSyndrome", "crop": "Soybean"}, {"idx": 13407, "y": 4, "label": "Soybean_YellowMosaic", "crop": "Soybean"}, {"idx": 2165, "y": 5, "label": "Groundnut_EarlyLeafSpot", "crop": "Groundnut"}, {"idx": 7622, "y": 6, "label": "Groundnut_LateLeafSpot", "crop": "Groundnut"}, {"idx": 3809, "y": 7, "label": "Groundnut_EarlyRust", "crop": "Groundnut"}, {"idx": 12106, "y": 8, "label": "Groundnut_Rust", "crop": "Groundnut"}, {"idx": 11280, "y": 9, "label": "Groundnut_NutritionDeficiency", "crop": "Groundnut"}, {"idx": 5528, "y": 10, "label": "Groundnut_Healthy", "crop": "Groundnut"}, {"idx": 2232, "y": 5, "label": "Groundnut_EarlyLeafSpot", "crop": "Groundnut"}, {"idx": 9267, "y": 6, "label": "Groundnut_LateLeafSpot", "crop": "Groundnut"}, {"idx": 4752, "y": 7, "label": "Groundnut_EarlyRust", "crop": "Groundnut"}, {"idx": 12953, "y": 8, "label": "Groundnut_Rust", "crop": "Groundnut"}, {"idx": 9973, "y": 9, "label": "Groundnut_NutritionDeficiency", "crop": "Groundnut"}, {"idx": 5195, "y": 10, "label": "Groundnut_Healthy", "crop": "Groundnut"}, {"idx": 1533, "y": 5, "label": "Groundnut_EarlyLeafSpot", "crop": "Groundnut"}, {"idx": 8796, "y": 6, "label": "Groundnut_LateLeafSpot", "crop": "Groundnut"}, {"idx": 4740, "y": 7, "label": "Groundnut_EarlyRust", "crop": "Groundnut"}, {"idx": 12099, "y": 8, "label": "Groundnut_Rust", "crop": "Groundnut"}, {"idx": 11480, "y": 9, "label": "Groundnut_NutritionDeficiency", "crop": "Groundnut"}, {"idx": 4864, "y": 10, "label": "Groundnut_Healthy", "crop": "Groundnut"}, {"idx": 2708, "y": 5, "label": "Groundnut_EarlyLeafSpot", "crop": "Groundnut"}, {"idx": 7823, "y": 6, "label": "Groundnut_LateLeafSpot", "crop": "Groundnut"}, {"idx": 4168, "y": 7, "label": "Groundnut_EarlyRust", "crop": "Groundnut"}, {"idx": 12992, "y": 8, "label": "Groundnut_Rust", "crop": "Groundnut"}, {"idx": 10778, "y": 9, "label": "Groundnut_NutritionDeficiency", "crop": "Groundnut"}, {"idx": 6758, "y": 10, "label": "Groundnut_Healthy", "crop": "Groundnut"}, {"idx": 3132, "y": 5, "label": "Groundnut_EarlyLeafSpot", "crop": "Groundnut"}, {"idx": 8190, "y": 6, "label": "Groundnut_LateLeafSpot", "crop": "Groundnut"}, {"idx": 3729, "y": 7, "label": "Groundnut_EarlyRust", "crop": "Groundnut"}, {"idx": 12129, "y": 8, "label": "Groundnut_Rust", "crop": "Groundnut"}, {"idx": 10795, "y": 9, "label": "Groundnut_NutritionDeficiency", "crop": "Groundnut"}, {"idx": 6703, "y": 10, "label": "Groundnut_Healthy", "crop": "Groundnut"}, {"idx": 368, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 589, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 840, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 369, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 602, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 821, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 120, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 556, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 843, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 254, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 505, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 1127, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 111, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 670, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 1035, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 167, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 435, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 897, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 192, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 564, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 878, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 342, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 404, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 950, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 231, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 498, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 1064, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}, {"idx": 51, "y": 11, "label": "Bean_AngularLeafSpot", "crop": "Bean"}, {"idx": 610, "y": 12, "label": "Bean_BeanRust", "crop": "Bean"}, {"idx": 927, "y": 13, "label": "Bean_Healthy", "crop": "Bean"}]}'''
open("/kaggle/working/explain.py", "w").write(EXPLAIN_PY)
open("/kaggle/working/explain_sample.json", "w").write(SAMPLE_JSON)

# the five custom-CNN CV results (the final step reads the best epochs from these: 63 epochs)
CV = {"custom_fold0.json": {"model": "custom", "fold": 0, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 65}, "minutes": 55.0, "accuracy": 0.9691304347826087, "macro_precision": 0.9613396756903746, "macro_recall": 0.9593005344154204, "macro_f1": 0.9568608930905815, "weighted_f1": 0.9690330121568047}, "custom_fold1.json": {"model": "custom", "fold": 1, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 58}, "minutes": 49.4, "accuracy": 0.9743478260869565, "macro_precision": 0.9809284143446144, "macro_recall": 0.9752785047246103, "macro_f1": 0.9778727850615406, "weighted_f1": 0.9743507061372609}, "custom_fold2.json": {"model": "custom", "fold": 2, "n_train": 9199, "n_val": 2299, "best_epochs": {"main": 66}, "minutes": 54.2, "accuracy": 0.9778164419312745, "macro_precision": 0.9849403494863272, "macro_recall": 0.9845323895986465, "macro_f1": 0.9846762149897482, "weighted_f1": 0.9778256172876079}, "custom_fold3.json": {"model": "custom", "fold": 3, "n_train": 9198, "n_val": 2300, "best_epochs": {"main": 67}, "minutes": 55.2, "accuracy": 0.9769565217391304, "macro_precision": 0.9882545298436233, "macro_recall": 0.967815131543636, "macro_f1": 0.9766675362593027, "weighted_f1": 0.976902717143345}, "custom_fold4.json": {"model": "custom", "fold": 4, "n_train": 9199, "n_val": 2299, "best_epochs": {"main": 57}, "minutes": 49.4, "accuracy": 0.9730317529360591, "macro_precision": 0.9837378726564159, "macro_recall": 0.9799171930269958, "macro_f1": 0.9816479705459127, "weighted_f1": 0.9730044679497855}}
os.makedirs(W + "/results/cv", exist_ok=True)
for name, row in CV.items():
    json.dump(row, open(W + "/results/cv/" + name, "w"))

ENV = dict(os.environ, PYTHONPATH=CODE)
def run(args):
    r = subprocess.run([sys.executable] + args, text=True, env=ENV)
    assert r.returncode == 0, "step failed: " + " ".join(args[:3])

run([S, "prep", "--work", W, "--audit_dir", CODE, "--bean_dir", BEAN, "--groundnut_dir", GN, "--soybean_dir", SOY])
run(["/kaggle/working/explain.py", "sample", "--work", W, "--sample", "/kaggle/working/explain_sample.json"])
run([S, "final", "--work", W, "--models", "custom", "--seeds", "42", "--keep_ckpt"])
run(["/kaggle/working/explain.py", "run", "--work", W, "--sample", "/kaggle/working/explain_sample.json"])

with zipfile.ZipFile("/kaggle/working/results_explain.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in (W + "/results/final/*", W + "/ckpt/*", W + "/explain/*"):
        for f in glob.glob(pat):
            if os.path.isfile(f): z.write(f, os.path.relpath(f, W))
print("DONE")
