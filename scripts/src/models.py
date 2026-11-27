# -*- coding: utf-8 -*-

"""
Model weights, loaded by default straight from the Hugging Face Hub
(gabrielkasmi/bdappv-models, deeppvmapper/ folder) at a pinned revision.
No local model folder: hf_hub_download fetches each file once into the
standard HF cache ($HF_HOME, ~/.cache/huggingface by default) and returns its
path; later calls (resumed runs, next departments) hit the cache.

Legacy mode: with local_model: True, the weights are read from
{model_dir}/{name}.pth instead (model_dir required).

Pinning the revision (a commit hash) means an update of the HF repo never
changes the models of a run unless hf_revision is changed in the config.
"""

import os

DEFAULT_REPO      = 'gabrielkasmi/bdappv-models'
DEFAULT_SUBFOLDER = 'deeppvmapper'
# commit holding the production weights (sha256 checked against the RunPod
# workspace copies: cls f00d68fc..., seg 9359b8b3...)
DEFAULT_REVISION  = '51db26116fa258d71aa451638e8de1724901b948'


def weights_path(configuration, name):
    """Path of {name}.pth: from the Hub (default) or from model_dir (local_model)."""
    if configuration.get('local_model', False):
        model_dir = configuration.get('model_dir')
        if not model_dir:
            raise ValueError('local_model is True but model_dir is not set')
        path = os.path.join(model_dir, name + '.pth')
        if not os.path.isfile(path):
            raise FileNotFoundError('local_model: {} not found'.format(path))
        print('[models] {} <- local {}'.format(name, path), flush=True)
        return path

    from huggingface_hub import hf_hub_download

    repo      = configuration.get('hf_repo')      or DEFAULT_REPO
    subfolder = configuration.get('hf_subfolder') or DEFAULT_SUBFOLDER
    revision  = configuration.get('hf_revision')  or DEFAULT_REVISION
    filename  = '{}/{}.pth'.format(subfolder, name) if subfolder else name + '.pth'
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    print('[models] {} <- {}@{} {}'.format(name, repo, revision[:7], filename), flush=True)
    return path
