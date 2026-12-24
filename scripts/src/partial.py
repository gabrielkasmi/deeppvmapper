# -*- coding: utf-8 -*-
"""
Mark of a PARTIAL imagery download: a small text file '.partial' written in
the tile folder, next to the rasters. A "sidecar" is nothing more than that:
a plain file that annotates the data sitting next to it.

The contract, defined here once and used by download_images.py, run.py and
main.py:
  - download_images.py writes one line per failed tile ('name<TAB>url<TAB>error')
    and exits 3; run.py then runs the zone on the available tiles and keeps
    the mark;
  - run.py writes INTERRUPTED when a download was killed mid-way (no per-tile
    detail available);
  - a complete download removes the mark (unmark);
  - main.py sees the mark -> run status 'partial', temp/ kept for the rerun;
  - run.py sees the mark -> [DONE-PARTIAL] marker, images kept, and a rerun
    retries only the missing tiles.
"""

import os

MARK = '.partial'
INTERRUPTED = 'download interrupted; partial imagery kept'


def path(folder):
    """Path of the mark of a tile folder (None when no folder is given)."""
    if not folder:
        return None
    return os.path.join(str(folder), MARK)


def is_partial(folder):
    """True when the tile folder carries a partial-download mark."""
    p = path(folder)
    return bool(p) and os.path.isfile(p)


def mark(folder, lines):
    """Write the mark with the given lines (one per failed tile)."""
    p = path(folder)
    if not p:
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        for line in lines:
            f.write('{}\n'.format(line))


def mark_interrupted(folder):
    """Mark a download killed mid-way (no per-tile detail available)."""
    mark(folder, [INTERRUPTED])


def unmark(folder):
    """Remove the mark (complete download: a previous mark is stale)."""
    p = path(folder)
    if p and os.path.isfile(p):
        os.remove(p)


def missing_count(folder):
    """Number of failed tiles listed in the mark; None when the download was
    merely interrupted (no per-tile detail); 0 when there is no mark."""
    p = path(folder)
    if not p or not os.path.isfile(p):
        return 0
    with open(p) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    if lines == [INTERRUPTED]:
        return None
    return len(lines)
