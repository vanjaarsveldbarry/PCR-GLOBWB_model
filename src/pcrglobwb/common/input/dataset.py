import functools
import os
import re

import netCDF4 as nc
import numpy as np
import zarr

# PCR-GLOBWB variable names and the names they may have in the netCDF file
ALTERNATIVE_NAMES = {
    "evapotranspiration": "referencePotET",
    "kc": "Cropcoefficient",
    "interceptCapInput": "Interceptioncapacity",
    "coverFractionInput": "Coverfraction",
    "fracVegCover": "vegetation_fraction",
    "minSoilDepthFrac": "minRootDepthFraction",
    "maxSoilDepthFrac": "maxRootDepthFraction",
    "arnoBeta": "arnoSchemeBeta",
}


def input_type(source, map_suffix=None):
    source = str(source)
    suffix = os.path.splitext(source.rstrip("/"))[1]
    if source == "None":
        return "none"
    # what float() accepts as a finite number, so not "nan" or "inf"; this check
    # must come before the map one: 0.001 also ends like a map of a series
    elif re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", source.strip()):
        return "number"
    elif suffix in (".nc", ".nc4"):
        return "netcdf"
    elif suffix == ".zarr":
        return "zarr"
    # .001, .002, ...: time steps of a PCRaster map series
    elif re.search(r"\.(map|ldd|\d{3})$", f"{source}{map_suffix or ''}"):
        return "pcrmap"
    raise ValueError(
        f"'{source}' is not a number, netCDF file, zarr store, PCRaster map or 'None'"
    )


def _open_netcdf(path):
    variables = dict(nc.Dataset(path).variables)
    for var in variables.values():
        chunks = var.chunking()
        # a chunk with a single time step is never needed again
        if var.ndim > 2 and chunks != "contiguous" and chunks[0] == 1:
            var.set_var_chunk_cache(size=0)
    attrs = {name: var.__dict__ for name, var in variables.items()}
    dims = {name: var.dimensions for name, var in variables.items()}
    return variables, attrs, dims


def _open_zarr(path):
    variables = dict(zarr.open_group(path, mode="r").arrays())
    # zarr keeps the fill value outside the attributes
    attrs = {
        name: {**var.attrs, "_FillValue": var.fill_value}
        for name, var in variables.items()
    }
    dims = {name: attrs[name]["_ARRAY_DIMENSIONS"] for name in variables}
    return variables, attrs, dims


class InputFile:
    """An open netCDF file or zarr store with the metadata that every read needs."""

    def __init__(self, path):
        self.path = path
        open_file = _open_zarr if input_type(path) == "zarr" else _open_netcdf
        self.variables, self.attrs, dims = open_file(path)
        # a zarr array may have no fill value
        for attrs in self.attrs.values():
            if attrs.get("_FillValue", 0) is None:
                attrs["_FillValue"] = 1e20
        # variable name: its dimensions, with latitude and longitude as lat and lon
        short = {"latitude": "lat", "longitude": "lon"}
        self.dims = {name: [short.get(dim, dim) for dim in dims[name]] for name in dims}
        self.dimensions = {dim for names in dims.values() for dim in names}
        if "latitude" in self.variables:
            self.variables["lat"] = self.variables["latitude"]
            self.variables["lon"] = self.variables["longitude"]
        # variable name: (selection, map or None) of the last read
        self.last_read = {}

    def fill_value(self, name):
        attrs = self.attrs[name]
        return attrs["_FillValue"] if "_FillValue" in attrs else attrs["missing_value"]

    def variable_name(self, name):
        name = str(name)
        if name == "automatic":
            candidates = [
                candidate
                for candidate in self.variables
                if candidate not in self.dimensions
                and candidate not in ("lat", "lon", "latitude", "longitude")
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"{self.path}: cannot choose a variable automatically, "
                    f"the candidates are {candidates}"
                )
            name = candidates[0]
        if name not in self.variables and ALTERNATIVE_NAMES.get(name) in self.variables:
            name = ALTERNATIVE_NAMES[name]
        return name

    @functools.cached_property
    def grid(self):
        # (lat, lon) of the cell centres
        return self.variables["lat"][:], self.variables["lon"][:]

    @functools.cached_property
    def time_axis(self):
        # (times, units, calendar, first year, last year)
        attrs = self.attrs["time"]
        units = attrs["units"]
        calendar_name = attrs.get("calendar", "standard")
        times = np.ma.getdata(self.variables["time"][:])
        first, last = nc.num2date(times[[0, -1]], units, calendar_name)
        return times, units, calendar_name, first.year, last.year
