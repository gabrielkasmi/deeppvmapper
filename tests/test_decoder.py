import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

pytest.importorskip('torch')
pytest.importorskip('osgeo')          # detection imports GDAL (the Docker image has it)
from detection import gpu_decodable      # noqa: E402


def _tif(path, compress, count=3):
    with rasterio.open(path, 'w', driver='GTiff', width=64, height=64, count=count, dtype='uint8',
                       crs='EPSG:3301', transform=from_origin(0, 64, 1, 1), compress=compress) as d:
        d.write(np.zeros((count, 64, 64), 'uint8'))
    return str(path)


def test_gpu_takes_jp2_and_jpeg_geotiff_in_rgb(tmp_path):
    assert gpu_decodable(str(tmp_path / 'a.jp2'), [1, 2, 3])
    assert gpu_decodable(_tif(tmp_path / 'j.tif', 'jpeg'), [1, 2, 3])
    assert not gpu_decodable(_tif(tmp_path / 'd.tif', 'deflate'), [1, 2, 3])
    assert not gpu_decodable(_tif(tmp_path / 'r.tif', 'deflate', 4), [1, 2, 3])
    assert not gpu_decodable(str(tmp_path / 'a.jp2'), [4, 1, 2])
