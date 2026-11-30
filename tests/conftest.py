"""
Tests of the DeepPVMapper post-segmentation steps. No network, no GPU: the
online services (pypvroof DSM queries, BD TOPO WFS, OSM) are mocked.

    python -m pytest -q tests
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'pipeline_components'))

# data_handlers imports cv2 for the per-tile merge; the functions tested here
# do not use it: an empty stand-in when OpenCV is not installed
try:
    import cv2  # noqa: F401
except Exception:
    sys.modules['cv2'] = types.ModuleType('cv2')
