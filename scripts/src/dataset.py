# -*- coding: utf-8 -*-

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision

import imagery


def extract_patch(tile_arr, x_offset, y_offset, patch_size):
    """The (3, patch_size, patch_size) uint8 patch of a tile at
    (x_offset, y_offset), zero-padded at the tile edges. Single definition,
    shared by InMemoryTileDataset and detection.py (which saves the positives)."""
    patch = tile_arr[:, y_offset:y_offset + patch_size, x_offset:x_offset + patch_size].copy()
    ph = patch_size - patch.shape[1]
    pw = patch_size - patch.shape[2]
    if ph > 0 or pw > 0:
        patch = np.pad(patch, [(0, 0), (0, ph), (0, pw)])
    return patch


class BDPVDatasetNoLabels(Dataset):
    """
    Label-free dataset for segmentation inference.
    Reads GeoTIFF thumbnails from a directory.
    """

    def __init__(self, img_dir, transform=None, extension='.tif'):
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith(extension)]
        self.img_dir   = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        image = torchvision.transforms.ToTensor()(Image.open(img_path).convert('RGB'))
        name  = self.img_names[idx]
        if self.transform:
            image = self.transform(image)
        return image, name


class InMemoryTileDataset(Dataset):
    """
    Label-free dataset built from a tile numpy array — no disk I/O during classification.

    tile_arr    : np.ndarray (3, H, W) uint8
    patch_meta  : list of (xOffset, yOffset, xNN, yNN) — one entry per patch
    patch_size  : int
    geotransform: GDAL geotransform tuple (ulx, xres, 0, uly, 0, yres)
    transform   : optional, applied to the uint8 patch tensor. Normally None:
                  the [0,1] scaling + ImageNet Normalize are done on the GPU
                  for the whole batch (Detection.run), which moves 4x fewer
                  bytes to the device than float32 and frees the CPU.

    Returns (image_tensor, name, idx) where:
      - image_tensor : (3, patch_size, patch_size) uint8
      - name  : geo-encoded filename matching save_geotiff output
      - idx   : original patch index for recovering patch_meta on positives
    """

    def __init__(self, tile_arr, patch_meta, patch_size, geotransform, transform=None):
        self.tile_arr      = tile_arr
        self.patch_meta    = patch_meta
        self.patch_size    = patch_size
        self.geotransform  = geotransform
        self.transform     = transform

    def __len__(self):
        return len(self.patch_meta)

    def __getitem__(self, idx):
        xOffset, yOffset, xNN, yNN = self.patch_meta[idx]
        patch = extract_patch(self.tile_arr, xOffset, yOffset, self.patch_size)

        # Name encodes the geo-centre, identical to save_geotiff naming
        x_geo, y_geo = imagery.px_to_geo(self.geotransform, xNN, yNN)
        name = '{}-{}.tif'.format(float(x_geo), float(y_geo))

        image = torch.from_numpy(np.ascontiguousarray(patch))
        if self.transform:
            image = self.transform(image)

        return image, name, idx
