"""Make the land mask of the global 30 arcmin ISIMIP runs.

usage: python make_landmask.py LDD CELL_AREA OUTPUT

The mask has all cells of the LDD that have a cell area. The cells without one are coastal
cells of DDM30 that would only divide by zero. The script stops if any of them receives
water from another cell, as the river network would then be cut.
"""
import os
import sys

import netCDF4 as nc
import numpy as np
import pcraster as pcr

ldd_file, area_file, output = sys.argv[1:4]

pcr.setclone(ldd_file)
ldd = pcr.readmap(ldd_file)
on_ldd = pcr.pcr2numpy(pcr.scalar(pcr.defined(ldd)), 0) > 0

with nc.Dataset(area_file) as ds:
    area = next(v for v in ds.variables.values() if v.ndim == 2)
    values = np.ma.filled(area[:].astype("f8"), 0.0)
    if ds["lat"][0] < ds["lat"][-1]:
        values = values[::-1]
if values.shape != on_ldd.shape:
    sys.exit("%s: grid %s, but the LDD has %s" % (area_file, values.shape, on_ldd.shape))

dropped = on_ldd & ~(values > 0)
upstream = pcr.pcr2numpy(pcr.accuflux(ldd, 1), 0)
if (upstream[dropped] > 1).any():
    sys.exit("%d cells without a cell area receive water from other cells" % (upstream[dropped] > 1).sum())

os.makedirs(os.path.dirname(output), exist_ok=True)
pcr.report(pcr.numpy2pcr(pcr.Boolean, (on_ldd & ~dropped).astype(np.int32), 0), output)
print("%s: %d cells; %d cells without a cell area left out" % (output, (on_ldd & ~dropped).sum(), dropped.sum()))
