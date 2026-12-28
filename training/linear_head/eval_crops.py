"""
One crop per image and per model, on the public bench (dev / test):

    python eval_crops.py <model> <out folder> [--smoke]      (on Modal: modal_eval.py)

Every image has one anchor (on its largest rooftop installation, else its centre) and one
299 px window around it, shifted at random but the same for every run. A model reads one
crop of its own size containing that window (the whole image, padded with black, if the
image is smaller): nothing is resampled. Segmentation is scored in the 299 px window only,
on the images with rooftop PV, without the classifier.

DeepPVMapper runs with its production weights and thresholds. The other encoders stay
frozen; a logistic regression (is there PV) and a linear layer on the patch features
(where) are fitted on dev, C of the regression and thresholds chosen by 5-fold cross-validation inside dev, and
everything is measured on test, with 50, 100, 200 and all dev images.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = 'gabrielkasmi/european_rooftoppv_bench'
REVISION = '51db26116fa258d71aa451638e8de1724901b948'       # DeepPVMapper weights
WINDOW, JITTER = 299, 75
VIEWS = (False, True)   # the crop and its left-right mirror: nothing turned or upside down
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SAT = ((0.430, 0.411, 0.296), (0.213, 0.156, 0.143))
FLAIR = (tuple(v / 255 for v in (105.66, 111.35, 102.18)), tuple(v / 255 for v in (52.23, 45.62, 44.30)))
DINOV3 = {'dinov3l_web': ('vitl16-pretrain-lvd1689m', IMAGENET), 'dinov3l_sat': ('vitl16-pretrain-sat493m', SAT),
          'dinov3_7b_web': ('vit7b16-pretrain-lvd1689m', IMAGENET),
          'dinov3_7b_sat': ('vit7b16-pretrain-sat493m', SAT)}
SIZES = dict(dpvm=299, dinov2=518, flair=512, **{k: 512 for k in DINOV3})
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def uniform(*key):
    return int(hashlib.md5(':'.join(map(str, key)).encode()).hexdigest()[:8], 16) / 16 ** 8


def window_at(ax, ay, key, W, H):
    """x0, y0, width, height of the common window around an anchor, shifted as drawn from key."""
    out = []
    for a, length, axis in ((ax, W, 'x'), (ay, H, 'y')):
        side = min(WINDOW, length)
        start = round(a + (2 * uniform(key, axis) - 1) * JITTER - side / 2)
        out.append((int(np.clip(start, 0, length - side)), side))
    (x0, w), (y0, h) = out
    return x0, y0, w, h


def window(r):
    """The window of a bench row: anchored on its largest rooftop installation, else its centre."""
    roofs = [Polygon(np.reshape(p, (-1, 2))) for l, p in zip(r['objects']['label'], r['objects']['polygon'])
             if l == 'pv_rooftop']
    if roofs:
        big = max(roofs, key=lambda g: g.area).buffer(0).representative_point()
        return window_at(big.x, big.y, r['id'], r['width'], r['height'])
    return window_at(r['width'] / 2, r['height'] / 2, r['id'], r['width'], r['height'])


def origin(start, side, length, size):
    """Start of the model crop, centred on the window and inside the image."""
    crop = min(size, length)
    return int(np.clip(start + side // 2 - crop // 2, 0, length - crop))


def polygons(r, label):
    return [p for l, p in zip(r['objects']['label'], r['objects']['polygon']) if l in label]


def draw(polys, W, H):
    m = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        d.polygon(p, fill=1)
    return np.array(m, bool)


def crop_sample(image, target, win, size, parts):
    """The crop of a model around the window: image, target (1 PV, 255 ignored), window and the
    installations in it (masks in window coordinates)."""
    H, W = target.shape
    x0, y0, w, h = win
    cx, cy = origin(x0, w, W, size), origin(y0, h, H, size)
    image, target = image[cy:cy + size, cx:cx + size], target[cy:cy + size, cx:cx + size]
    ch, cw = target.shape
    pad = [(0, size - ch), (0, size - cw)]
    return dict(image=np.pad(image, pad + [(0, 0)]), target=np.pad(target, pad, constant_values=255),
                box=(x0 - cx, y0 - cy, w, h), parts=parts)


def sample(r, size):
    """The crop of one bench row."""
    W, H = r['width'], r['height']
    win = x0, y0, w, h = window(r)
    roof = draw(polygons(r, ('pv_rooftop',)), W, H)
    ignore = draw(polygons(r, ('pv_ground', 'unsure')), W, H) & ~roof
    parts = [draw([p], W, H)[y0:y0 + h, x0:x0 + w] for p in polygons(r, ('pv_rooftop',))]
    return crop_sample(np.array(r['image'].convert('RGB')), np.where(ignore, 255, roof).astype(np.uint8), win,
                       size, [q for q in parts if q.any()])


def cut(a, box):
    x, y, w, h = box
    return a[..., y:y + h, x:x + w]


def tensor(images, stats):
    x = torch.from_numpy(np.stack(images)).to(DEVICE).permute(0, 3, 1, 2).float() / 255
    mean, std = (torch.tensor(v, device=DEVICE).view(1, 3, 1, 1) for v in stats)
    return (x - mean) / std


# ---------------------------------------------------------------- encoders

def encoder(name):
    """-> function: images -> (global vector [B, D], patch map [B, C, g, g])."""
    if name == 'flair':
        import timm
        from safetensors.torch import load_file
        repo = 'FLAIR-HUB_LC-A_RGB_swinlarge-upernet'
        weights = load_file(hf_hub_download('IGNF/' + repo, repo + '.safetensors'))
        prefix = 'model.encoders.AERIAL_RGBI.seg_model.model.'
        m = timm.create_model('swin_large_patch4_window12_384', features_only=True, pretrained=False, img_size=512)
        state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        missing, unexpected = m.load_state_dict(state, strict=False)
        assert not [k for k in missing + unexpected if 'attn_mask' not in k and 'relative_position_index' not in k], \
            (missing, unexpected)
        m.to(DEVICE).eval()

        def run(x):
            levels = [f.permute(0, 3, 1, 2).float() for f in m(x)]
            patch = torch.cat([F.interpolate(f, size=(32, 32), mode='bilinear', align_corners=False)
                               for f in levels], 1)
            return torch.cat([levels[-1].mean((2, 3)), levels[-1].amax((2, 3))], 1), patch
        return run, FLAIR

    from transformers import AutoModel
    repo, stats = ('facebook/dinov2-large', IMAGENET) if name == 'dinov2' else \
        ('facebook/dinov3-' + DINOV3[name][0], DINOV3[name][1])
    m = AutoModel.from_pretrained(repo, dtype=torch.bfloat16 if '7b' in name else torch.float32).to(DEVICE).eval()
    step = 14 if name == 'dinov2' else 16
    skip = 1 + getattr(m.config, 'num_register_tokens', 0) if name != 'dinov2' else 1

    def run(x):
        h = m(pixel_values=x).last_hidden_state.float()     # normalised tokens of the last layer
        side = x.shape[-1] // step
        patch = h[:, skip:]
        return torch.cat([h[:, 0], patch.mean(1)], 1), patch.transpose(1, 2).reshape(len(x), -1, side, side)
    return run, stats


def view(a, mirrored):
    return (a[:, ::-1] if mirrored else a).copy()


@torch.inference_mode()
def extract(run, stats, samples, views):
    """Features of every sample under the given views (mirrored or not), on the CPU."""
    jobs = [view(s['image'], v) for s in samples for v in views]
    glob, patch = [], []
    for k in range(0, len(jobs), 8):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=DEVICE == 'cuda'):
            g, p = run(tensor(jobs[k:k + 8], stats))
        glob.append(g.float().cpu())
        patch.append(p.half().cpu())
        if k % 800 == 0:
            print('features', k, '/', len(jobs), flush=True)
    return torch.cat(glob).numpy(), torch.cat(patch)


# ---------------------------------------------------------------- heads

def fit_cls(x, y, c=0.01):
    mean, std = x.mean(0), x.std(0) + 1e-6
    lr = LogisticRegression(C=c, max_iter=2000).fit((x - mean) / std, y)
    return lambda z: lr.predict_proba((z - mean) / std)[:, 1]


GRID_C = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]


def best_threshold(scores, truth):
    """The classifier threshold with the best F1, and that F1."""
    grid = np.arange(0.05, 0.96, 0.01)
    f1 = [2 * ((scores >= v) & truth).sum() / max((scores >= v).sum() + truth.sum(), 1) for v in grid]
    return float(grid[int(np.argmax(f1))]), float(max(f1))


def fit_seg(patch, targets, rows, size, steps=None, epochs=48, batch=16):
    """Batch norm and a 1x1 convolution on the patch features, BCE + Dice at the crop resolution."""
    steps = steps or -(-epochs * len(rows) // batch)     # every image the same number of times
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    head = torch.nn.Sequential(torch.nn.BatchNorm2d(patch.shape[1]), torch.nn.Conv2d(patch.shape[1], 1, 1)).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    order = np.array([], int)
    for _ in range(steps):
        if len(order) < batch:
            order = np.concatenate([order, rng.permutation(rows)])
        take, order = order[:batch], order[batch:]
        logits = F.interpolate(head(patch[take].to(DEVICE).float()), size=(size, size), mode='bilinear',
                               align_corners=False)[:, 0]
        t = targets[take].to(DEVICE)
        valid = (t != 255).float()
        t = (t == 1).float()
        prob = logits.sigmoid() * valid
        dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
        bce = (F.binary_cross_entropy_with_logits(logits, t, reduction='none') * valid).sum() / valid.sum()
        opt.zero_grad()
        (bce + dice).backward()
        opt.step()
        sched.step()
    head.eval()
    return head


@torch.inference_mode()
def predict_seg(head, patch, rows, size):
    out = []
    for k in range(0, len(rows), 16):
        p = head(patch[rows[k:k + 16]].to(DEVICE).float())
        out += list(F.interpolate(p, size=(size, size), mode='bilinear', align_corners=False)[:, 0].sigmoid().cpu())
    return [p.numpy() for p in out]


def apply_cls(saved, x):
    """p(PV) from a saved classification head (mean, std, coef, intercept)."""
    z = (torch.from_numpy(x) - saved['mean']) / saved['std']
    return torch.sigmoid(z.double() @ saved['coef'].double() + saved['intercept']).numpy()


def load_seg(state):
    """The segmentation head from its saved state."""
    dim = state['1.weight'].shape[1]
    head = torch.nn.Sequential(torch.nn.BatchNorm2d(dim), torch.nn.Conv2d(dim, 1, 1))
    head.load_state_dict(state)
    return head.to(DEVICE).eval()


# ---------------------------------------------------------------- metrics

def pixels(s, mask):
    """Counts in the common window."""
    t = cut(s['target'], s['box'])
    gt, pred = t == 1, mask & (t != 255)
    return dict(inter=int((pred & gt).sum()), union=int((pred | gt).sum()), pred=int(pred.sum()), gt=int(gt.sum()),
                iou=float((pred & gt).sum() / max((pred | gt).sum(), 1)), installations=len(s['parts']),
                found=int(sum((mask & q).sum() >= 0.5 * q.sum() for q in s['parts'])))


def scores_of(f, t):
    y, p = f.y.to_numpy(), f.score.to_numpy() >= t
    if y.min() == y.max():
        return {}
    tp, fp = (p & (y == 1)).sum(), (p & (y == 0)).sum()
    recall, precision = tp / (y == 1).sum(), tp / max(tp + fp, 1)
    return dict(n=len(f), positives=int(y.sum()), ap=average_precision_score(y, f.score),
                auc=roc_auc_score(y, f.score), recall=recall, precision=precision, false_alarm=fp / (y == 0).sum(),
                f1=2 * precision * recall / max(precision + recall, 1e-9))


def seg_of(f):
    i = f['inter'].sum()
    return dict(n=len(f), iou=i / max(f['union'].sum(), 1), mean_iou=f['iou'].mean(),
                f1=2 * i / max(f['pred'].sum() + f['gt'].sum(), 1),
                precision=i / max(f['pred'].sum(), 1), recall=i / max(f['gt'].sum(), 1),
                found=f['found'].sum() / max(f['installations'].sum(), 1))


def interval(f, fn, n=1000):
    rng = np.random.default_rng(0)
    groups = [g.index.to_numpy() for _, g in f.groupby(['cell', 'block_x', 'block_y'])]
    out = []
    for _ in range(n):
        v = fn(f.loc[np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])])
        if v is not None:
            out.append(v)
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def report(cls, seg, threshold):
    """One row per group of test images."""
    groups = [('all', None, None), ('all but France', 'cell', lambda v: v != 'fr20'),
              ('not drawn from DPVM', 'origin', lambda v: ~v.isin(['det', 'dpvm']))]
    for column in ('country', 'cell', 'gsd_m'):
        groups += [('{}={}'.format(column, v), column, lambda s, v=v: s == v) for v in sorted(cls[column].unique())]
    out = []
    for name, column, keep in groups:
        a, b = (f if column is None else f[keep(f[column])] for f in (cls, seg))
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        row = dict(group=name)
        row.update({'cls_' + k: v for k, v in scores_of(a, threshold).items()})
        if 'cls_ap' in row:
            for k in ('ap', 'recall', 'precision', 'f1'):
                row['cls_{}_lo'.format(k)], row['cls_{}_hi'.format(k)] = \
                    interval(a, lambda x: scores_of(x, threshold).get(k))
        if len(b):
            row.update({'seg_' + k: v for k, v in seg_of(b).items()})
            row['seg_iou_lo'], row['seg_iou_hi'] = interval(b, lambda x: seg_of(x)['iou'])
        out.append(row)
    return pd.DataFrame(out)


def save(out, name, tag, meta, scores, counts, masks, info):
    """scores: id -> probability; counts: id -> pixel counts (positive test images)."""
    test = meta[meta.split == 'test']
    cls = test[(test.n_rooftop > 0) | test.negative].assign(y=lambda x: (x.n_rooftop > 0).astype(int),
                                                           score=lambda x: x.id.map(scores))
    seg = test[test.n_rooftop > 0].merge(pd.DataFrame.from_dict(counts, orient='index'), left_on='id',
                                         right_index=True)
    folder = os.path.join(out, name, tag)
    os.makedirs(folder, exist_ok=True)
    test.assign(score=test.id.map(scores))[['id', 'score']].to_csv(os.path.join(folder, 'scores.csv'), index=False)
    seg.to_csv(os.path.join(folder, 'segmentation.csv'), index=False)
    np.savez_compressed(os.path.join(folder, 'masks.npz'), **{str(k): v for k, v in masks.items()})
    res = report(cls, seg, info['threshold'])
    res.to_csv(os.path.join(folder, 'metrics.csv'), index=False)
    with open(os.path.join(folder, 'run.json'), 'w') as f:
        json.dump(info, f)
    print('==', name, tag, info, flush=True)
    print(res.head(3)[[c for c in res.columns if not c.endswith(('_lo', '_hi'))]].round(3).T.to_string(), flush=True)


# ---------------------------------------------------------------- runs

def dpvm(out, meta, samples):
    def load(n):
        path = hf_hub_download('gabrielkasmi/bdappv-models', 'deeppvmapper/{}.pth'.format(n), revision=REVISION)
        return torch.load(path, map_location='cpu', weights_only=False).to(DEVICE).eval()

    cls, seg = load('model_bdappv_cls'), load('model_bdappv_seg')
    test = meta[meta.split == 'test']
    scores, counts, masks = {}, {}, {}
    with torch.inference_mode():
        ids = list(test.id)
        for k in range(0, len(ids), 64):
            x = tensor([samples[i]['image'] for i in ids[k:k + 64]], IMAGENET)
            scores.update(zip(ids[k:k + 64], F.softmax(cls(x).float(), 1)[:, 1].cpu().tolist()))
        ids = list(test[test.n_rooftop > 0].id)
        for k in range(0, len(ids), 64):        # min-max of the output over 64, as in the pipeline
            x = tensor([samples[i]['image'] for i in ids[k:k + 64]], IMAGENET)
            y = seg(x)['out'].float()
            y = ((y - y.min()) / (y.max() - y.min() + 1e-9) >= 0.46)[:, 0].cpu().numpy()
            for i, m in zip(ids[k:k + 64], y):
                masks[i] = cut(m, samples[i]['box'])
                counts[i] = pixels(samples[i], masks[i])
    save(out, 'dpvm', 'all', meta, scores, counts, masks, dict(model='dpvm', threshold=0.4, seg_threshold=0.46))


def probe(name, out, meta, samples, smoke):
    size = SIZES[name]
    run, stats = encoder(name)
    dev, test = meta[meta.split == 'dev'], meta[meta.split == 'test']
    variants = len(VIEWS)
    dev_x, dev_p = extract(run, stats, [samples[i] for i in dev.id], VIEWS)
    test_x, test_p = extract(run, stats, [samples[i] for i in test.id], (False,))
    del run
    torch.cuda.empty_cache()
    targets = torch.from_numpy(np.stack([view(samples[i]['target'], v) for i in dev.id for v in VIEWS]))
    test_index = {i: n for n, i in enumerate(test.id)}
    positive = list(test[test.n_rooftop > 0].id)
    dev_ids = list(dev.id)
    order = sorted(range(len(dev_ids)), key=lambda n: uniform('curve', dev_ids[n]))
    fold = np.array([int(uniform('fold', r.cell, r.block_x, r.block_y) * 5) for r in dev.itertuples()])
    known = ((dev.n_rooftop > 0) | dev.negative).to_numpy()
    y = (dev.n_rooftop > 0).to_numpy().astype(int)

    def rows(images):
        return np.array([n * variants + k for n in images for k in range(variants)])

    for n in ([len(order)] if smoke else [50, 100, 200, len(order)]):
        chosen = order[:n]
        oofs, probs = {c: {} for c in GRID_C}, {}
        for f in range(5):
            train = [i for i in chosen if fold[i] != f]
            held = [i for i in chosen if fold[i] == f]
            labelled = [i for i in train if known[i]]
            for c in GRID_C:
                cls = fit_cls(dev_x[rows(labelled)], np.repeat(y[labelled], variants), c)
                oofs[c].update(zip(held, cls(dev_x[rows(held)][::variants]) if held else []))
            head = fit_seg(dev_p, targets, rows(train), size, steps=50 if smoke else None)
            held = [i for i in held if y[i]]
            probs.update(zip(held, predict_seg(head, dev_p, [i * variants for i in held], size)))

        k = [i for i in chosen if known[i]]
        t = y[k].astype(bool)
        ap_c = {c: average_precision_score(t, [oofs[c][i] for i in k]) for c in GRID_C}
        best_c = max(ap_c, key=ap_c.get)

        seg_grid = np.arange(0.05, 0.96, 0.05)

        def dev_iou(v):
            c = [pixels(samples[dev_ids[i]], cut(p >= v, samples[dev_ids[i]]['box'])) for i, p in probs.items()]
            return sum(x['inter'] for x in c) / max(sum(x['union'] for x in c), 1)

        iou = [dev_iou(v) for v in seg_grid]
        seg_threshold = float(seg_grid[int(np.argmax(iou))])
        head = fit_seg(dev_p, targets, rows(chosen), size, steps=50 if smoke else None)
        counts, masks = {}, {}
        for i, p in zip(positive, predict_seg(head, test_p, [test_index[i] for i in positive], size)):
            masks[i] = cut(p >= seg_threshold, samples[i]['box'])
            counts[i] = pixels(samples[i], masks[i])

        tag = 'all' if n == len(order) else 'n{}'.format(n)
        # the classifier with C chosen on dev, and with C = 0.01 (ablation); same segmentation
        for folder, c in ((out, best_c), (out + '_fixed_c', 0.01)):
            threshold, f1 = best_threshold(np.array([oofs[c][i] for i in k]), t)
            cls = fit_cls(dev_x[rows(k)], np.repeat(y[k], variants), c)
            scores = dict(zip(test.id, cls(test_x).tolist()))
            save(folder, name, tag, meta, scores, counts, masks,
                 dict(model=name, crop=size, dev_images=n, threshold=threshold, seg_threshold=seg_threshold,
                      dev_f1=f1, seg_epochs=48, views=list(VIEWS), dev_iou=float(max(iou)), C=c,
                      dev_ap=float(ap_c[c])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=SIZES)
    ap.add_argument('out')
    ap.add_argument('--smoke', action='store_true', help='40 images per split, short training')
    a = ap.parse_args()
    data = load_dataset(REPO)
    rows, samples = [], {}
    for split in ('dev', 'test'):
        part = data[split]
        if a.smoke:
            part = part.shuffle(seed=0).select(range(60))
        for r in part:
            samples[r['id']] = sample(r, SIZES[a.model])
            rows.append({k: r[k] for k in ('id', 'cell', 'country', 'gsd_m', 'origin', 'block_x', 'block_y',
                                           'n_rooftop', 'n_ground', 'n_unsure')} | dict(split=split))
    meta = pd.DataFrame(rows)
    meta['negative'] = (meta.n_rooftop + meta.n_ground + meta.n_unsure) == 0
    print(a.model, 'crop', SIZES[a.model], meta.split.value_counts().to_dict(), flush=True)
    if a.model == 'dpvm':
        dpvm(a.out, meta, samples)
    else:
        probe(a.model, a.out, meta, samples, a.smoke)


if __name__ == '__main__':
    main()
