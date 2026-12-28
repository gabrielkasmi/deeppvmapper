"""
The published linear heads (DINOv3 7B) and DeepPVMapper on the official BDAPPV IGN test
split, with the protocol of the bench and the thresholds already fixed (on Modal):

    HF_TOKEN=... modal run --detach modal_eval.py::bdappv
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from scipy import ndimage
from sklearn.metrics import average_precision_score

from eval_crops import (DEVICE, IMAGENET, REVISION, apply_cls, crop_sample, cut, encoder, extract, load_seg,
                        pixels, predict_seg, tensor, window_at)


def anchor(mask):
    """A pixel of the largest installation, the one closest to its centre; else the image centre."""
    parts, n = ndimage.label(mask)
    if not n:
        return mask.shape[1] / 2, mask.shape[0] / 2
    y, x = np.nonzero(parts == 1 + np.argmax(np.bincount(parts.ravel())[1:]))
    k = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
    return float(x[k]), float(y[k])


def sample(r, size):
    image = np.array(r['image'].convert('RGB'))
    H, W = image.shape[:2]
    mask = np.array(r['mask'].convert('L')) > 127 if r['has_mask'] else np.zeros((H, W), bool)
    win = x0, y0, w, h = window_at(*anchor(mask), r['identifiant'], W, H)
    labels, n = ndimage.label(mask[y0:y0 + h, x0:x0 + w])
    return crop_sample(image, mask.astype(np.uint8), win, size, [labels == k + 1 for k in range(n)])


def heads():
    get = lambda n: hf_hub_download('gabrielkasmi/bdappv-models', 'linear-head/' + n)
    cfg = json.load(open(get('config.json')))
    cls = torch.load(get('cls.pt'), weights_only=True)
    state = torch.load(get('seg.pt'), weights_only=True)
    return cfg, cls, load_seg(state)


def metrics(truth, score, threshold, counts):
    hit = score >= threshold
    tp, fp = (hit & truth).sum(), (hit & ~truth).sum()
    total = {k: sum(c[k] for c in counts) for k in ('inter', 'union', 'pred', 'gt', 'found', 'installations')}
    return dict(accuracy=(hit == truth).mean(), ap=average_precision_score(truth, score),
                precision=tp / max(tp + fp, 1), recall=tp / truth.sum(),
                f1=2 * tp / (hit.sum() + truth.sum()), false_alarm=fp / (~truth).sum(),
                iou=total['inter'] / total['union'], seg_f1=2 * total['inter'] / (total['pred'] + total['gt']),
                found=total['found'] / total['installations'])


def main(out):
    data = load_dataset('gabrielkasmi/bdappv', 'ign', split='test')
    truth = np.array(data['has_mask'], bool)
    positive = np.flatnonzero(truth)
    print(len(data), 'images,', len(positive), 'with PV', flush=True)
    table = data.remove_columns(['image', 'mask']).to_pandas()
    results = {}

    # DINOv3 7B and the published heads
    cfg, cls, seg = heads()
    samples = [sample(r, cfg['input_size']) for r in data]
    run, stats = encoder('dinov3_7b_web')
    x, p = extract(run, stats, samples, (False,))
    del run
    torch.cuda.empty_cache()
    score = apply_cls(cls, x)
    counts = [pixels(samples[i], cut(m >= cfg['seg_threshold'], samples[i]['box']))
              for i, m in zip(positive, predict_seg(seg, p, list(positive), cfg['input_size']))]
    results['dinov3_7b_linear'] = metrics(truth, score, cfg['threshold'], counts)
    table['score_dino'] = score
    table.loc[positive, 'iou_dino'] = [c['iou'] for c in counts]
    del p, seg, samples
    torch.cuda.empty_cache()

    # DeepPVMapper, as in the bench
    def load(n):
        path = hf_hub_download('gabrielkasmi/bdappv-models', 'deeppvmapper/{}.pth'.format(n), revision=REVISION)
        return torch.load(path, map_location='cpu', weights_only=False).to(DEVICE).eval()

    samples = [sample(r, 299) for r in data]
    cnn, unet = load('model_bdappv_cls'), load('model_bdappv_seg')
    score, counts = [], []
    with torch.inference_mode():
        for k in range(0, len(samples), 64):
            score += F.softmax(cnn(tensor([s['image'] for s in samples[k:k + 64]], IMAGENET)).float(), 1)[:, 1] \
                .cpu().tolist()
        for k in range(0, len(positive), 64):
            take = positive[k:k + 64]
            y = unet(tensor([samples[i]['image'] for i in take], IMAGENET))['out'].float()
            y = ((y - y.min()) / (y.max() - y.min() + 1e-9) >= 0.46)[:, 0].cpu().numpy()
            counts += [pixels(samples[i], cut(m, samples[i]['box'])) for i, m in zip(take, y)]
    score = np.array(score)
    results['deeppvmapper'] = metrics(truth, score, 0.4, counts)
    table['score_dpvm'] = score
    table.loc[positive, 'iou_dpvm'] = [c['iou'] for c in counts]

    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, 'per_image.csv'), index=False)
    results = {m: {k: round(float(v), 4) for k, v in r.items()} for m, r in results.items()}
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=1)
    print('RESULTS', json.dumps(results), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
