# -*- coding: utf-8 -*-

"""
Model weights: taken from model_dir when present, otherwise downloaded once
from the Hugging Face Hub (gabrielkasmi/bdappv-models, deeppvmapper/ folder)
at a pinned revision, then copied into model_dir so the next runs (and
resumed runs) find them locally.

Pinning the revision (a commit hash) means an update of the HF repo never
changes the models of a run unless hf_revision is changed in the config.
"""

import os
import shutil

DEFAULT_REPO      = 'gabrielkasmi/bdappv-models'
DEFAULT_SUBFOLDER = 'deeppvmapper'
# commit holding the production weights (sha256 checked against the RunPod
# workspace copies: cls f00d68fc..., seg 9359b8b3...)
DEFAULT_REVISION  = '51db26116fa258d71aa451638e8de1724901b948'


def ensure_weights(configuration):
    """
    Makes sure {model_dir}/{cls_model}.pth and {model_dir}/{seg_model}.pth
    exist, downloading the missing ones. Sets configuration['model_dir']
    (defaults to ./weights when empty). Returns the list of downloaded files.
    """
    model_dir = configuration.get('model_dir') or 'weights'
    configuration['model_dir'] = model_dir
    names = [configuration.get('cls_model'), configuration.get('seg_model')]
    missing = [n for n in names if n and not os.path.isfile(os.path.join(model_dir, n + '.pth'))]
    if not missing:
        print('[models] weights found in {}'.format(model_dir), flush=True)
        return []

    from huggingface_hub import hf_hub_download

    repo      = configuration.get('hf_repo')      or DEFAULT_REPO
    subfolder = configuration.get('hf_subfolder') or DEFAULT_SUBFOLDER
    revision  = configuration.get('hf_revision')  or DEFAULT_REVISION
    os.makedirs(model_dir, exist_ok=True)

    downloaded = []
    for name in missing:
        filename = '{}/{}.pth'.format(subfolder, name) if subfolder else name + '.pth'
        print('[models] {}.pth not in {}: downloading {}@{} {}'.format(
            name, model_dir, repo, revision[:7], filename), flush=True)
        cached = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
        target = os.path.join(model_dir, name + '.pth')
        tmp = target + '.part'
        shutil.copyfile(cached, tmp)
        os.replace(tmp, target)          # never leave a truncated .pth behind
        downloaded.append(target)
    return downloaded
