"""Agreement of Grad-CAM / LIME maps with hand-drawn lesion boxes (Section 4.9.5).
usage: python iou_analysis.py maps.npz per_image.csv annotations.json out_prefix
Images marked "diffuse" (whole leaf) are not scored."""
import sys, json, csv
import numpy as np
maps, per_image, ann, out = sys.argv[1:5]
z = np.load(maps, allow_pickle=True)
crop = {int(r['idx']): r['crop'] for r in csv.DictReader(open(per_image))}
pos = {int(i): k for k, i in enumerate(z['idx'])}
A = json.load(open(ann))
boxes_by_id = A['annotations']
diffuse = A.get('diffuse', [])
def topk(m, k):
    m = m.astype(np.float64) + np.random.RandomState(0).rand(*m.shape) * 1e-9   # tie-break
    t = np.partition(m.ravel(), -k)[-k]
    return m >= t
rows = []
for sid, boxes in boxes_by_id.items():
    sid = int(sid); i = pos[sid]
    B = np.zeros((224, 224), bool)
    for x0, y0, x1, y1 in boxes:
        B[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))] = 1
    iou = lambda M: (M & B).sum() / max((M | B).sum(), 1)
    g = z['gc'][i].astype(np.float32); L = z['lime'][i].astype(np.float32)
    G25 = g >= np.quantile(g, .75); LP = L > 0
    k = int(B.sum()); Ga = topk(g, k); La = topk(L, k)
    rng = np.random.RandomState(sid)
    rg = []; rl = []
    for _ in range(300):
        s = (rng.randint(224), rng.randint(224))
        rg.append(iou(np.roll(Ga, s, (0, 1)))); rl.append(iou(np.roll(La, s, (0, 1))))
    py, px = np.unravel_index(np.argmax(g), g.shape)
    a = B.mean()
    rows.append(dict(id=sid, crop=crop[sid], area=a, gc25_area=G25.mean(), gc25=iou(G25), lime_pos=iou(LP), lime_pos_area=LP.mean(),
        gc_am=iou(Ga), gc_ref=np.mean(rg), lime_am=iou(La), lime_ref=np.mean(rl), hit=bool(B[py, px]),
        gc25_max=min(a, .25) / max(a, .25), limepos_max=min(a, LP.mean()) / max(a, LP.mean())))
with open(out + '_per_image.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def summ(rs):
    f = lambda k: float(np.mean([r[k] for r in rs]))
    return dict(n=len(rs), area=f('area'), gc25=f('gc25'), gc25_area=f('gc25_area'), gc25_match=int(sum(r['gc25'] > .5 for r in rs)),
        gc25_possible=int(sum(r['gc25_max'] > .5 for r in rs)), gc_am=f('gc_am'), gc_ref=f('gc_ref'),
        gc_am_gt_ref=int(sum(r['gc_am'] > r['gc_ref'] for r in rs)), hit=int(sum(r['hit'] for r in rs)),
        lime_pos=f('lime_pos'), lime_match=int(sum(r['lime_pos'] > .5 for r in rs)), lime_area=f('lime_pos_area'),
        lime_possible=int(sum(r['limepos_max'] > .5 for r in rs)),
        lime_am=f('lime_am'), lime_ref=f('lime_ref'), lime_am_gt_ref=int(sum(r['lime_am'] > r['lime_ref'] for r in rs)))
S = {c: summ([r for r in rows if r['crop'] == c]) for c in sorted({r['crop'] for r in rows})}
S['All'] = summ(rows)
S['diffuse_excluded'] = {c: sum(1 for d in diffuse if crop[int(d)] == c) for c in sorted(set(crop.values()))}
S['diffuse_total'] = len(diffuse)
json.dump(S, open(out + '_summary.json', 'w'), indent=1)
print(json.dumps(S, indent=1))
