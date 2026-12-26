import os
import sys

import netCDF4 as nc
import numpy as np
import pcraster as pcr

_files = {}


def trace_variable(field, name):
    """Append field to trace_variable/<name>_<module>_L<line>.nc, one step per call.

    Written relative to the working directory, which is the maps/ output directory during a run.
    """
    caller = sys._getframe(1)
    module = os.path.splitext(os.path.basename(caller.f_code.co_filename))[0]
    key = f"{name}_{module}_L{caller.f_lineno}"

    if key not in _files:
        _files[key] = _create(f"trace_variable/{key}.nc", name)
    rootgrp = _files[key]

    step = len(rootgrp.dimensions["step"])
    rootgrp["step"][step] = step
    rootgrp[name][step] = pcr.pcr2numpy(pcr.spatial(pcr.scalar(field)), np.nan)
    # the runner ends with os._exit, so files are never closed
    rootgrp.sync()


def _create(path, name):
    clone = pcr.boolean(1.0)
    lats = np.unique(pcr.pcr2numpy(pcr.ycoordinate(clone), np.nan))[::-1]
    lons = np.unique(pcr.pcr2numpy(pcr.xcoordinate(clone), np.nan))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    rootgrp = nc.Dataset(path, "w")
    rootgrp.createDimension("step", None)
    rootgrp.createDimension("lat", len(lats))
    rootgrp.createDimension("lon", len(lons))

    rootgrp.createVariable("step", "i4", ("step",)).long_name = (
        "trace_variable call number"
    )
    lat = rootgrp.createVariable("lat", "f8", ("lat",))
    lat.standard_name = "latitude"
    lat.units = "degrees_north"
    lat[:] = lats
    lon = rootgrp.createVariable("lon", "f8", ("lon",))
    lon.standard_name = "longitude"
    lon.units = "degrees_east"
    lon[:] = lons

    rootgrp.createVariable(
        name,
        "f4",
        ("step", "lat", "lon"),
        fill_value=np.nan,
        chunksizes=(1, len(lats), len(lons)),
    )
    return rootgrp
