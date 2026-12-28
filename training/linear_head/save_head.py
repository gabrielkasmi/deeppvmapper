"""
Fits the two linear heads of one frozen encoder on all of dev, with the C and thresholds
of its evaluation, saves them, reloads the file and scores test with it (on Modal):

    HF_TOKEN=... modal run --detach modal_eval.py::export --model dinov3_7b_web

heads.pt holds everything but the backbone:
    cls: mean, std, coef, intercept   p = sigmoid((x - mean) / std @ coef + intercept),
                                      x = [class token, mean patch token]
    seg: state of BatchNorm2d + Conv2d(1x1) on the patch tokens; logits are upsampled to
         the crop size (bilinear), then sigmoid
"""
import json
import os
import sys

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import model_info
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from eval_crops import (DINOV3, REPO, SIZES, VIEWS, apply_cls, cut, encoder, extract, fit_seg, load_seg, pixels,
                        predict_seg, sample, uniform, view)


def main(name, out, run_json):
    size = SIZES[name]
    info = json.loads(run_json)
    data = load_dataset(REPO)
    samples, meta = {}, {'dev': [], 'test': []}
    for split in meta:
        for r in data[split]:
            samples[r['id']] = sample(r, size)
            meta[split].append((r['id'], r['n_rooftop'], r['n_ground'] + r['n_unsure']))
    dev_ids, test_ids = ([i for i, _, _ in meta[s]] for s in ('dev', 'test'))

    run, stats = encoder(name)
    dev_x, dev_p = extract(run, stats, [samples[i] for i in dev_ids], VIEWS)
    test_x, test_p = extract(run, stats, [samples[i] for i in test_ids], (False,))
    del run
    torch.cuda.empty_cache()
    targets = torch.from_numpy(np.stack([view(samples[i]['target'], v) for i in dev_ids for v in VIEWS]))

    known = [n for n, (_, roof, other) in enumerate(meta['dev']) if roof or not other]
    rows = [n * len(VIEWS) + k for n in known for k in range(len(VIEWS))]
    y = np.repeat([int(meta['dev'][n][1] > 0) for n in known], len(VIEWS))
    mean, std = dev_x[rows].mean(0), dev_x[rows].std(0) + 1e-6
    lr = LogisticRegression(C=info['C'], max_iter=2000).fit((dev_x[rows] - mean) / std, y)
    # the order of the rows of dev sets the order of the batches: same as in eval_crops
    order = sorted(range(len(dev_ids)), key=lambda n: uniform('curve', dev_ids[n]))
    seg = fit_seg(dev_p, targets, np.array([n * len(VIEWS) + k for n in order for k in range(len(VIEWS))]), size)

    folder = os.path.join(out, name)
    os.makedirs(folder, exist_ok=True)
    repo = 'facebook/dinov3-' + DINOV3[name][0]
    card = dict(backbone=repo, backbone_revision=model_info(repo).sha, input_size=size,
                image_mean=stats[0], image_std=stats[1], threshold=info['threshold'],
                seg_threshold=info['seg_threshold'], C=info['C'], train=REPO + ' dev',
                train_revision=data['dev']._fingerprint, dev_images=len(dev_ids))
    torch.save(dict(card=card,
                    cls=dict(mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                             coef=torch.from_numpy(lr.coef_[0]), intercept=float(lr.intercept_[0])),
                    seg={k: v.cpu() for k, v in seg.state_dict().items()}), os.path.join(folder, 'heads.pt'))

    # check: score test with the file just written
    saved = torch.load(os.path.join(folder, 'heads.pt'), map_location='cpu', weights_only=True)
    p = apply_cls(saved['cls'], test_x)
    head = load_seg(saved['seg'])
    index = {i: n for n, i in enumerate(test_ids)}
    scored = [(index[i], int(roof > 0)) for i, roof, other in meta['test'] if roof or not other]
    positive = [i for i, roof, _ in meta['test'] if roof]
    counts = [pixels(samples[i], cut(m >= info['seg_threshold'], samples[i]['box']))
              for i, m in zip(positive, predict_seg(head, test_p, [index[i] for i in positive], size))]
    truth, score = np.array([t for _, t in scored]), np.array([p[n] for n, _ in scored])
    hit = score >= info['threshold']
    card['test'] = dict(ap=float(average_precision_score(truth, score)),
                        f1=float(2 * (hit & (truth == 1)).sum() / (hit.sum() + truth.sum())),
                        iou=sum(x['inter'] for x in counts) / sum(x['union'] for x in counts))
    with open(os.path.join(folder, 'card.json'), 'w') as f:
        json.dump(card, f, indent=1)
    print(json.dumps(card, indent=1), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
