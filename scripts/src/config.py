# -*- coding: utf-8 -*-
"""
Shared readers of the config.yml parameters used by several pipeline steps.

Single definition: characterization.py and postprocessing.py must agree on
the kWp window and the split rules, so they read them here instead of
re-parsing them each their own way.
"""

import pandas as pd


def choice(configuration, key, default, allowed):
    """configuration[key], `default` when unset; raises when not in `allowed`."""
    value = configuration.get(key)
    value = default if value is None else value
    if value not in allowed:
        raise ValueError('{} must be one of {}, got {!r}'.format(key, allowed, value))
    return value


def kwp_window(configuration):
    """(kwp_min, kwp_max) of the kWp window ]kwp_min, kwp_max[; kwp_max None = no upper bound."""
    kwp_min = float(configuration.get('kwp_min', 1.0))
    kwp_max = configuration.get('kwp_max')
    return kwp_min, (None if kwp_max in (None, '', 'none') else float(kwp_max))


def kwp_kept(kwp, kwp_min, kwp_max):
    """True where kWp is in the window ]kwp_min, kwp_max[ or unknown (NaN)."""
    kwp = pd.Series(kwp, dtype=float)
    ok = kwp > kwp_min
    if kwp_max is not None:
        ok &= kwp < kwp_max
    return (kwp.isna() | ok).values


def split_params(configuration):
    """The split rules parameters (scripts/src/splits.py)."""
    return dict(
        max_planes=int(configuration.get('split_max_planes', 16)),
        opposite_deg=float(configuration.get('split_opposite_deg', 150.0)),
        same_deg=float(configuration.get('split_same_deg', 30.0)))
