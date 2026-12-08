# -*- coding: utf-8 -*-

"""
Machine-dependent runtime settings, resolved once at startup so the same image
behaves sensibly on any pod (e.g. A40 / RTX 4090 with 6 to 12 vCPU).

On RunPod-style containers os.cpu_count() reports the HOST's cores (often 64+)
while the container is capped by a cgroup CPU quota. torch, OpenCV and numpy
size their thread pools on os.cpu_count(), which oversubscribes the quota and
gets the whole container throttled by the kernel. configure_threads() caps
them to the real budget.
"""

import math
import os


def cgroup_cpu_quota():
    """Effective CPU quota of the container (cgroup v2, then v1), or None."""
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            quota, period = f.read().split()
            if quota != 'max':
                return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us') as f:
            quota = int(f.read())
        with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as f:
            period = int(f.read())
        if quota > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def effective_cpu_count():
    """CPUs this process may actually use: min(cgroup quota, affinity, cores)."""
    candidates = [os.cpu_count() or 1]
    try:
        candidates.append(len(os.sched_getaffinity(0)))
    except AttributeError:      # macOS
        pass
    quota = cgroup_cpu_quota()
    if quota is not None:
        candidates.append(max(1, math.floor(quota)))
    return max(1, min(candidates))


def configure_threads(torch_and_cv2=True):
    """Caps torch / OpenCV intra-op threads to the real CPU budget. Returns it.

    torch_and_cv2=False (step-3-only run) leaves torch and OpenCV unimported:
    importing torch loads its own OpenMP runtime next to numpy's / scikit-learn's,
    which made pypvroof segfault on macOS."""
    n = effective_cpu_count()
    if torch_and_cv2:
        try:
            import torch
            torch.set_num_threads(n)
        except Exception:
            pass
        try:
            import cv2
            cv2.setNumThreads(n)
        except Exception:
            pass
    print('[runtime] CPU budget: {} (os.cpu_count={}, cgroup quota={})'.format(
        n, os.cpu_count(), cgroup_cpu_quota()), flush=True)
    return n


def resolve_decode_workers(value):
    """
    'auto' -> one decode process per ~2 CPUs (a single JP2/OpenJPEG decode of
    these tiles drives ~1.5-2 cores), leaving room for the main process.
    Any integer is used as is.
    """
    if value in (None, 'auto'):
        return max(1, effective_cpu_count() // 2)
    return max(1, int(value))


def _nvidia_gpu_present():
    """An NVIDIA GPU is exposed to this machine/container (device node or nvidia-smi)."""
    import shutil
    return os.path.exists('/dev/nvidia0') or shutil.which('nvidia-smi') is not None


def select_device(requested):
    """
    Torch device for inference. config `device`:
      'auto' (default)  cuda > mps > cpu, as before (local runs on a Mac use
                        mps) -- except on a machine that has an NVIDIA GPU
                        whose CUDA is not usable (faulty host, "CUDA unknown
                        error"): there the run fails instead of silently
                        running for hours on the CPU
      'cuda'            the GPU is required
      'mps' / 'cpu'     forced
    """
    import torch
    requested = (requested or 'auto').lower()
    cuda_error = ("CUDA is not usable on this machine although an NVIDIA GPU is "
                  "present (torch.cuda.is_available() is False; see the torch "
                  "warning above and nvidia-smi). Restart or change the machine, "
                  "or set device: 'cpu' in config.yml to run on the CPU anyway.")
    if requested == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if _nvidia_gpu_present():
            raise RuntimeError(cuda_error)
        if torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(cuda_error)
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError("device: 'mps' but MPS is not available")
    return requested
