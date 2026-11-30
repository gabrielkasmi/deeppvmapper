"""Merge of the polygons cut by a tile border (data_handlers.merge_across_tiles)."""
import shapely

import data_handlers


def sq(x0, y0, x1, y1):
    return {'PX': [], 'LAMB93': [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def polys(merged):
    return {(t, k): shapely.Polygon(v['LAMB93']) for t, p in merged.items() for k, v in p.items()}


def test_polygons_touching_across_tiles_are_merged():
    merged = {'A': {0: sq(0, 0, 10, 5)}, 'B': {0: sq(10.2, 0, 14, 5)}}
    out, n = data_handlers.merge_across_tiles(merged)
    p = polys(out)
    assert n == 1 and len(p) == 1
    (tile, _), geom = next(iter(p.items()))
    assert tile == 'A'                                    # tile holding most of the area
    assert geom.bounds == (0, 0, 14, 5)
    assert abs(geom.area - 70) < 0.05                     # seam of one pixel closed


def test_same_tile_and_distant_polygons_untouched():
    merged = {'A': {0: sq(0, 0, 10, 5), 1: sq(10.1, 0, 12, 5)},   # same tile: not this step's job
              'B': {0: sq(50, 0, 60, 5)}}                         # far away
    out, n = data_handlers.merge_across_tiles(merged)
    assert n == 0 and len(polys(out)) == 3


def test_chain_across_three_tiles():
    merged = {'A': {0: sq(0, 0, 10, 5)}, 'B': {0: sq(10, 0, 20, 5)}, 'C': {0: sq(20, 0, 22, 5)}}
    out, n = data_handlers.merge_across_tiles(merged)
    p = polys(out)
    assert n == 2 and len(p) == 1
    assert next(iter(p.values())).bounds == (0, 0, 22, 5)


def test_merged_ids_do_not_clash():
    merged = {'A': {0: sq(0, 0, 10, 5), 1: sq(100, 0, 110, 5)},
              'B': {0: sq(10, 0, 12, 5), 1: sq(110, 0, 112, 5)}}
    out, n = data_handlers.merge_across_tiles(merged)
    assert n == 2 and len(polys(out)) == 2
