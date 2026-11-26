# -*- coding: utf-8 -*-

"""
Lightweight run profiling.

Every pipeline stage records its wall-clock duration into a process-wide
TIMINGS object; main.py dumps it to {outputs_dir}/timings_{dpt}.json at the
end of the run (also on failure). Combined with `--max-tiles N`, this gives a
cheap per-stage profile of a department on whatever machine the run lands on
(the host/GPU/CPU-quota description is stored alongside the numbers so runs
on different pods can be compared).

Usage:
    from timing import TIMINGS
    with TIMINGS.stage('segmentation/inference'):
        ...
    TIMINGS.tile({'tile': name, 'decode_wait_s': 1.2, ...})
"""

import json
import os
import platform
import time
from collections import OrderedDict
from contextlib import contextmanager


class Timings:

    def __init__(self):
        self.stages = OrderedDict()   # name -> cumulated seconds
        self.counts = OrderedDict()   # name -> number of calls
        self.tiles  = []              # per-tile classification records
        self.t_start = time.perf_counter()

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0)

    def add(self, name, seconds, verbose=True):
        self.stages[name] = self.stages.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1
        if verbose:
            print('[timing] {}: {:.1f}s'.format(name, seconds), flush=True)

    def tile(self, record):
        self.tiles.append(record)

    def dump(self, path, **meta):
        out = {
            'meta'    : dict(meta, host=host_info()),
            'total_s' : round(time.perf_counter() - self.t_start, 2),
            'stages'  : {k: {'seconds': round(v, 2), 'calls': self.counts[k]}
                         for k, v in self.stages.items()},
            'tiles'   : self.tiles,
        }
        if self.tiles:
            keys = [k for k, v in self.tiles[0].items() if isinstance(v, (int, float))]
            out['tiles_mean'] = {
                k: round(sum(t.get(k, 0) for t in self.tiles) / len(self.tiles), 2)
                for k in keys
            }
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        print('[timing] profile written to {}'.format(path), flush=True)


def _cgroup_cpu_quota():
    """Effective CPU quota of the container (cgroup v2, then v1), or None.
    os.cpu_count() reports the HOST's cores, not what the pod may use."""
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            quota, period = f.read().split()
            if quota != 'max':
                return round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        pass
    try:
        with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us') as f:
            quota = int(f.read())
        with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as f:
            period = int(f.read())
        if quota > 0:
            return round(quota / period, 2)
    except (OSError, ValueError):
        pass
    return None


def host_info():
    info = {
        'platform'      : platform.platform(),
        'python'        : platform.python_version(),
        'os_cpu_count'  : os.cpu_count(),
        'cpu_quota'     : _cgroup_cpu_quota(),
    }
    try:
        info['sched_affinity'] = len(os.sched_getaffinity(0))
    except AttributeError:   # macOS
        pass
    try:
        import torch
        info['torch'] = torch.__version__
        info['torch_threads'] = torch.get_num_threads()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info['gpu'] = props.name
            info['gpu_mem_gb'] = round(props.total_memory / 1024 ** 3, 1)
            info['cuda'] = torch.version.cuda
    except Exception:
        pass
    try:
        from osgeo import gdal
        info['gdal'] = gdal.__version__
    except Exception:
        pass
    return info


TIMINGS = Timings()
