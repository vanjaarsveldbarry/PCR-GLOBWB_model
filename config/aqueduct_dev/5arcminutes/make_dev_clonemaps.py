"""Prepare the clone maps of a dev run with a few of the 53 global clones.

usage: python make_dev_clonemaps.py MASK_DIR OUTPUT_DIR CLONE [CLONE ...]

- mask_M1.map, mask_M2.map, ...: links to the masks of the given clones (the runners number their clones from 1)
- clone_merged.map, landmask_merged.map: extent and landmask of the MODFLOW model that covers all of them
"""
import os
import sys

import numpy as np
import pcraster as pcr

mask_dir, output_dir = sys.argv[1:3]
clones = [int(clone) for clone in sys.argv[3:]]

os.makedirs(output_dir, exist_ok=True)

masks = []
for number, clone in enumerate(clones, start=1):
    source = os.path.join(mask_dir, "mask_M%02d.map" % clone)
    os.symlink(source, os.path.join(output_dir, "mask_M%d.map" % number))
    pcr.setclone(source)
    mask = pcr.pcr2numpy(pcr.scalar(pcr.boolean(pcr.readmap(source))), 0) > 0
    masks.append((pcr.clone().west(), pcr.clone().north(), pcr.clone().cellSize(), mask))

cell = masks[0][2]
west = min(m[0] for m in masks)
north = max(m[1] for m in masks)
east = max(m[0] + m[3].shape[1] * cell for m in masks)
south = min(m[1] - m[3].shape[0] * cell for m in masks)

merged = np.zeros((round((north - south) / cell), round((east - west) / cell)), dtype=np.int32)
for mask_west, mask_north, _, mask in masks:
    row = round((north - mask_north) / cell)
    col = round((mask_west - west) / cell)
    merged[row:row + mask.shape[0], col:col + mask.shape[1]][mask] = 1

pcr.setclone(merged.shape[0], merged.shape[1], cell, west, north)
pcr.report(pcr.spatial(pcr.boolean(1)), os.path.join(output_dir, "clone_merged.map"))
pcr.report(pcr.numpy2pcr(pcr.Boolean, merged, 0), os.path.join(output_dir, "landmask_merged.map"))

print("extent for the ini file: xmin %.4f ymin %.4f xmax %.4f ymax %.4f" % (west, south, east, north))
