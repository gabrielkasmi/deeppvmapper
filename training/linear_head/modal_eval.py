"""
The GPU jobs on Modal (L40S), each with the HF_TOKEN of the caller for the gated DINOv3,
passed to its containers only for the run:

    modal run --detach modal_eval.py::main --models dpvm,dinov2,...   [--smoke]   # the bench
    modal run --detach modal_eval.py::export --model dinov3_7b_web                # save its heads
    modal run --detach modal_eval.py::bdappv                                      # heads on BDAPPV

Results land in the volume pvbench: /results, /models, /bdappv.
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.8.0', 'torchvision==0.23.0', 'timm==1.0.30', 'transformers==5.27.1',
                      'datasets==5.2.0', 'safetensors', 'huggingface_hub', 'pandas', 'numpy', 'pillow',
                      'scikit-learn', 'scipy', 'shapely'))
for script in ('eval_crops.py', 'save_head.py', 'bdappv_eval.py'):
    image = image.add_local_file(os.path.join(HERE, script), '/code/' + script)
app = modal.App('pvbench')
volume = modal.Volume.from_name('pvbench', create_if_missing=True)
token = modal.Secret.from_dict({'HF_TOKEN': os.environ.get('HF_TOKEN', '')} if modal.is_local() else {})
SMALL = dict(image=image, gpu='L40S', cpu=8, memory=32768, volumes={'/vol': volume}, secrets=[token])
LARGE = dict(SMALL, memory=98304)       # the 7B models


def script(*args):
    try:
        subprocess.run(['python', '-u', '/code/' + args[0], *args[1:]], check=True)
    finally:
        volume.commit()


def evaluate(model, smoke):
    script('eval_crops.py', model, '/vol/smoke' if smoke else '/vol/results', *(['--smoke'] if smoke else []))


@app.function(timeout=3 * 3600, **SMALL)
def probe(model: str, smoke: bool):
    evaluate(model, smoke)


@app.function(timeout=4 * 3600, **LARGE)
def probe_7b(model: str, smoke: bool):
    evaluate(model, smoke)


@app.function(timeout=2 * 3600, **LARGE)
def heads(model: str):
    with open('/vol/results/{}/all/run.json'.format(model)) as f:
        script('save_head.py', model, '/vol/models', f.read())


@app.function(timeout=2 * 3600, **LARGE)
def bdappv_test():
    script('bdappv_eval.py', '/vol/bdappv')


@app.local_entrypoint()
def main(models: str, smoke: bool = False):
    calls = [(m, (probe_7b if '7b' in m else probe).spawn(m, smoke)) for m in models.split(',')]
    for model, call in calls:
        try:
            call.get()
            print(model, 'done')
        except Exception as e:
            print(model, 'FAILED', repr(e)[:300])


@app.local_entrypoint()
def export(model: str = 'dinov3_7b_web'):
    heads.remote(model)


@app.local_entrypoint()
def bdappv():
    bdappv_test.remote()
