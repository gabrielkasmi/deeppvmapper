# Linear heads on frozen encoders (rooftop PV)

Trains a classification head (logistic regression: is there PV) and a segmentation head (batch
norm and a 1x1 convolution on the patch features: where) on a frozen encoder (DINOv3, DINOv2,
FLAIR-HUB), and measures them on
[european_rooftoppv_bench](https://huggingface.co/datasets/gabrielkasmi/european_rooftoppv_bench):
heads fitted on `dev`, everything measured on `test`.

| file | role |
|---|---|
| `eval_crops.py` | one crop per image (nothing resampled), features, the two heads, metrics |
| `save_head.py` | fits the heads of one model on `dev`, saves them, checks the file on `test` |
| `bdappv_eval.py` | the published heads and DeepPVMapper on the BDAPPV IGN test split |
| `modal_eval.py` | runs the three on Modal (L40S) |

```bash
export HF_TOKEN=...   # DINOv3 weights are gated: accept their licence on the Hub
modal run --detach modal_eval.py::main --models dpvm,dinov2,flair,dinov3l_web,dinov3_7b_web
modal run --detach modal_eval.py::export --model dinov3_7b_web
modal run --detach modal_eval.py::bdappv
```

The DINOv3 7B heads are published in
[bdappv-models/linear-head](https://huggingface.co/gabrielkasmi/bdappv-models/tree/main/linear-head)
(head weights CC-BY-4.0; DINOv3 under its own licence). They are not wired into the pipeline.
