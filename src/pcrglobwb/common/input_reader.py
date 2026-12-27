import calendar
import collections
import datetime
import functools
import logging
import math
import os
import re
from typing import NamedTuple

import netCDF4 as nc
import numpy as np
import pcraster as pcr
import pyinterp
import xarray as xr
import zarr
from osgeo import gdal

from pcrglobwb.common import virtualOS as vos

gdal.UseExceptions()

logger = logging.getLogger(__name__)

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
    # "number", "netcdf", "zarr", "tbl", "pcrmap" or None if not recognised
    # the number check must come first: 0.001 also ends like a map of a series
    try:
        if math.isfinite(float(source)):
            return "number"
    except ValueError:
        pass
    kind = {".nc": "netcdf", ".nc4": "netcdf", ".zarr": "zarr", ".tbl": "tbl"}.get(
        os.path.splitext(source.rstrip("/"))[1]
    )
    # .001, .002, ...: time steps of a PCRaster map series
    if kind is None and re.search(r"\.(map|ldd|\d{3})$", f"{source}{map_suffix or ''}"):
        return "pcrmap"
    return kind


class Crop(NamedTuple):
    # the part of an input grid that covers the clone; lat is descending
    yslice: slice
    xslice: slice
    lat: np.ndarray
    lon: np.ndarray
    # for the clone rows and columns: the cell within the crop, and whether they lie in it
    y: np.ndarray
    y_inside: np.ndarray
    x: np.ndarray
    x_inside: np.ndarray


class Grid(NamedTuple):
    values: np.ndarray
    crop: Crop
    fill_value: float
    valuescale: object = pcr.Scalar


class InputFile:
    """An open netCDF file or zarr store with the metadata that every read needs."""

    def __init__(self, path):
        self.path = path
        self.is_zarr = input_type(path) == "zarr"
        if self.is_zarr:
            group = zarr.open_group(path, mode="r")
            self.variables = dict(group.arrays())
            self.dimensions = {
                dim
                for var in self.variables.values()
                for dim in var.attrs["_ARRAY_DIMENSIONS"]
            }
            self.close = group.store.close
        else:
            dataset = nc.Dataset(path)
            self.variables = dict(dataset.variables)
            self.dimensions = set(dataset.dimensions)
            self.close = dataset.close
            for var in self.variables.values():
                chunks = var.chunking()
                # a chunk with a single time step is never needed again
                if var.ndim > 2 and chunks != "contiguous" and chunks[0] == 1:
                    var.set_var_chunk_cache(size=0)
        if "latitude" in self.variables:
            self.variables["lat"] = self.variables["latitude"]
            self.variables["lon"] = self.variables["longitude"]
        self.crops = {}
        # variable name: (selection, map or None) of the last read
        self.last_read = {}

    @functools.cached_property
    def times(self):
        return np.ma.getdata(self.variables["time"][:])

    @functools.cached_property
    def time_units(self):
        # (units, calendar)
        nctime = self.variables["time"]
        attributes = nctime.attrs if self.is_zarr else nctime.__dict__
        return attributes["units"], attributes.get("calendar", "standard")

    @functools.cached_property
    def year_range(self):
        return tuple(
            stamp.year for stamp in nc.num2date(self.times[[0, -1]], *self.time_units)
        )


class InputReader:
    """Reads model inputs onto the clone grid.

    Creating the reader sets the PCRaster clone for the whole process. The clone must not
    change afterwards: its attributes are read once.
    """

    # least recently used files are closed beyond this, as forcing may have a file per month
    MAX_OPEN_FILES = 32

    def __init__(self, inputDir, cloneMap):
        self.inputDir = inputDir
        self._files = collections.OrderedDict()

        cloneMap = self._full_path(cloneMap)
        pcr.setclone(cloneMap)
        logger.info(f"clone set from {cloneMap}")
        clone = pcr.clone()
        cellsize = clone.cellSize()
        self.clone = {
            "cellsize": round(cellsize * 360000.0) / 360000.0,
            "rows": clone.nrRows(),
            "cols": clone.nrCols(),
            "lon": pcr.pcr2numpy(pcr.xcoordinate(pcr.boolean(1.0)), np.nan)[0, :],
            "lat": pcr.pcr2numpy(pcr.ycoordinate(pcr.boolean(1.0)), np.nan)[:, 0],
        }

    def read(
        self,
        source,
        varName="automatic",
        dateInput=None,
        time_index_method=None,
        isLddMap=False,
        isNomMap=False,
        cover=None,
        specificFillValue=None,
        method="nearest",
        map_suffix=None,
        tbl_keys=None,
    ):
        # source: netCDF file, zarr store, PCRaster map, number or "None"; files on a different grid than the clone are resampled.
        # varName, dateInput, time_index_method and specificFillValue apply to netCDF files and zarr stores only
        # method: "nearest" or "bilinear"; no effect on numbers and .tbl files
        # map_suffix: completes source when source is the prefix of a series of PCRaster maps; ignored for other inputs
        # tbl_keys: map with the key of each cell to look up in source; required for .tbl files, ignored for other inputs
        logger.debug(f"read file/value: {source}")

        if method == "bilinear" and (isLddMap or isNomMap):
            raise ValueError(
                f"{source}: bilinear regridding is invalid for LDD and nominal maps"
            )
        kind = input_type(source, map_suffix)
        if (
            source != "None"
            and kind not in ("netcdf", "zarr")
            and map_suffix is None
            and (varName != "automatic" or dateInput is not None)
        ):
            raise ValueError(
                f"{source} is not a netCDF file or zarr store, but variable {varName} "
                f"and date {dateInput} were requested"
            )

        grid = None
        if source == "None":
            if cover is None:
                return None
            PCRmap = pcr.spatial(pcr.scalar(cover))

        elif kind == "number":
            PCRmap = pcr.spatial(pcr.scalar(float(source)))

        elif kind == "tbl":
            PCRmap = self._read_tbl(self._full_path(source), tbl_keys)

        elif kind in ("netcdf", "zarr"):
            PCRmap = self._read_variable(
                self._full_path(source),
                varName,
                dateInput,
                time_index_method,
                specificFillValue,
                method,
            )

        elif kind == "pcrmap":
            grid = self._read_pcrmap(
                self._full_path(f"{source}{map_suffix or ''}"), method
            )

        else:
            raise ValueError(
                f"'{source}' is not a number, netCDF file, zarr store, .tbl file or PCRaster map"
            )

        if grid is not None:
            PCRmap = self._regrid_to_clone(grid, method)

        # make sure the values have the correct type
        if isLddMap:
            codes = pcr.scalar(PCRmap)
            PCRmap = pcr.ldd(pcr.ifthen((codes > 0.0) & (codes < 10.0), PCRmap))
        if isNomMap:
            PCRmap = pcr.nominal(pcr.ifthen(pcr.scalar(PCRmap) > 0.0, PCRmap))

        if cover is not None:
            PCRmap = pcr.cover(PCRmap, cover)

        return PCRmap

    def read_upstream_discharge(self, ncFile, dateInput):
        ncFile = self._full_path(ncFile)
        logger.debug(f"Reading Upstream Discharge: {ncFile}")
        ds = xr.open_dataset(ncFile, chunks="auto", engine="netcdf4")
        discharge = ds["discharge"].sel(time=dateInput).compute()
        # the file is on the clone grid but may cover only part of it, or none
        discharge = discharge.reindex(
            lat=self.clone["lat"],
            lon=self.clone["lon"],
            method="nearest",
            tolerance=0.1 * self.clone["cellsize"],
        ).fillna(0.0)
        # numpy2pcr ignores strides
        values = np.ascontiguousarray(discharge.values)
        outPCR = pcr.numpy2pcr(pcr.Scalar, values, 0.0)
        ds.close()
        return outPCR

    # TODO: variable names should be handled by configuration/ini
    def has_variable(self, ncFile, varName):
        return str(varName) in self._open(self._full_path(ncFile)).variables

    def _full_path(self, path):
        if not path:
            raise ValueError("input file name is empty")
        full_path = vos.getFullPath(path, self.inputDir)
        if not full_path.startswith("http") and not os.path.exists(full_path):
            raise FileNotFoundError(
                f"input file '{path}' does not exist or has an unsupported suffix "
                f"(looked for {full_path})"
            )
        return full_path

    def _open(self, path):
        f = self._files.get(path)
        if f is None:
            f = self._files[path] = InputFile(path)
            if len(self._files) > self.MAX_OPEN_FILES:
                self._files.popitem(last=False)[1].close()
        else:
            self._files.move_to_end(path)
        return f

    @staticmethod
    def _variable_name(f, varName):
        varName = str(varName)
        if varName == "automatic":
            coordinates = ("lat", "lon", "latitude", "longitude")
            for name in f.variables:
                if name not in f.dimensions and name not in coordinates:
                    varName = name
        if varName not in f.variables and ALTERNATIVE_NAMES.get(varName) in f.variables:
            varName = ALTERNATIVE_NAMES[varName]
        return varName

    @staticmethod
    def _get_time_index(f, varName, n_steps, dateInput, time_index_method):
        path = f.path
        if dateInput is None:
            if n_steps != 1:
                raise ValueError(
                    f"{path} (variable: {varName}) has {n_steps} time steps, "
                    "but no date was given to select one"
                )
            return 0
        if time_index_method == "Yes":
            # climatology index (1-based): day of year, or month for files with 12 values
            return int(dateInput) - 1

        date = dateInput
        if isinstance(date, str):
            date = datetime.datetime.strptime(date, "%Y-%m-%d")
        if time_index_method == "month":
            return date.month - 1
        if time_index_method == "yearly":
            date = datetime.datetime(date.year, 1, 1)
        elif time_index_method == "monthly":
            date = datetime.datetime(date.year, date.month, 1)
        else:
            date = datetime.datetime(date.year, date.month, date.day)

        times = f.times
        units, calendar_name = f.time_units
        if time_index_method in (
            "yearly",
            "monthly",
            "daily_seasonal",
            "daily",
        ):
            # if the desired year is not available, use the first or last available year
            first_year, last_year = f.year_range
            year = min(max(date.year, first_year), last_year)
            if year != date.year:
                is_leap_day = date.month == 2 and date.day == 29
                day = 28 if is_leap_day and not calendar.isleap(year) else date.day
                date = datetime.datetime(year, date.month, day)
                logger.warning(
                    f"Date {dateInput} NOT available in {path} (variable: {varName}); "
                    f"using {date:%Y-%m-%d} instead."
                )

        date_num = nc.date2num(date, units, calendar_name)
        idx = int(np.searchsorted(times, date_num))
        if idx < len(times):
            stamp = nc.num2date(times[idx], units, calendar_name)
            n_fields = {"yearly": 1, "monthly": 2}.get(time_index_method, 3)
            if (stamp.year, stamp.month, stamp.day)[:n_fields] == (
                date.year,
                date.month,
                date.day,
            )[:n_fields]:
                logger.debug(f"Using time step {stamp} for {date:%Y-%m-%d}")
                return idx

        if date_num > times[-1]:
            select = "before"
        elif time_index_method == "daily" or date_num < times[0]:
            select = "after"
        else:
            select = "before"
        if select == "before":
            idx -= 1
        date_string = nc.num2date(times[idx], units, calendar_name)
        logger.warning(
            f"{path} (variable: {varName}) has no time step for {date:%Y-%m-%d}; "
            f"using the one {select} it instead: {date_string}"
        )
        return idx

    def _read_variable(
        self, path, varName, dateInput, time_index_method, specificFillValue, method
    ):
        # only works for square cells and if cellsizeClone <= cellsizeInput
        f = self._open(path)
        varName = self._variable_name(f, varName)
        logger.debug(f"reading variable: {varName} from the file: {path}")

        var = f.variables[varName]
        if f.is_zarr:
            dims = [
                {"latitude": "lat", "longitude": "lon"}.get(dim, dim)
                for dim in var.attrs["_ARRAY_DIMENSIONS"]
            ]
        else:
            dims = {2: [], 3: ["time"], 4: ["time", "level"]}[var.ndim] + ["lat", "lon"]
            if var.ndim == 4:
                logger.warning(
                    f"{path} ({varName}) is 4D; last two dims read as lat/lon"
                )

        time_index = None
        if "time" in dims:
            time_index = self._get_time_index(
                f,
                varName,
                var.shape[dims.index("time")],
                dateInput,
                time_index_method,
            )
        elif dateInput is not None:
            raise ValueError(
                f"{path} (variable: {varName}) has no time dimension, "
                f"but date {dateInput} was requested"
            )

        selected = (time_index, specificFillValue, method)
        last_selected, PCRmap = f.last_read.get(varName, (None, None))
        if selected == last_selected and PCRmap is not None:
            return PCRmap

        if method not in f.crops:
            f.crops[method] = self._crop_to_clone(
                f.variables["lat"][:], f.variables["lon"][:], method, path
            )
        crop = f.crops[method]
        index = {"time": time_index, "level": 0, "lat": crop.yslice, "lon": crop.xslice}
        values = var[tuple(index[dim] for dim in dims)]
        if dims.index("lon") < dims.index("lat"):
            # numpy2pcr ignores strides, so it would misread a transposed view
            values = np.ascontiguousarray(values.T)

        fill_value = specificFillValue
        if fill_value is None and f.is_zarr:
            fill_value = vos.MV if var.fill_value is None else var.fill_value
        elif fill_value is None:
            fill_value = (
                var._FillValue if hasattr(var, "_FillValue") else var.missing_value
            )

        PCRmap = self._regrid_to_clone(Grid(values, crop, float(fill_value)), method)
        # keep the map only once it is asked for again, so that daily inputs hold no memory
        f.last_read[varName] = (
            selected,
            PCRmap if selected == last_selected else None,
        )
        return PCRmap

    def _read_tbl(self, table, tbl_keys):
        return pcr.lookupscalar(table, tbl_keys)

    def _read_pcrmap(self, mapFile, method):
        dataset = gdal.Open(mapFile)
        xUL, cellsize, _, yUL, _, _ = dataset.GetGeoTransform()
        lat = yUL - (np.arange(dataset.RasterYSize) + 0.5) * cellsize
        lon = xUL + (np.arange(dataset.RasterXSize) + 0.5) * cellsize
        crop = self._crop_to_clone(lat, lon, method, mapFile)
        yslice, xslice = crop.yslice, crop.xslice
        band = dataset.GetRasterBand(1)
        values = band.ReadAsArray(
            xslice.start,
            yslice.start,
            xslice.stop - xslice.start,
            yslice.stop - yslice.start,
        )
        valuescale = {
            "VS_BOOLEAN": pcr.Boolean,
            "VS_NOMINAL": pcr.Nominal,
            "VS_ORDINAL": pcr.Ordinal,
            "VS_SCALAR": pcr.Scalar,
            "VS_DIRECTION": pcr.Directional,
            "VS_LDD": pcr.Ldd,
        }[dataset.GetMetadataItem("PCRASTER_VALUESCALE")]
        return Grid(values, crop, band.GetNoDataValue(), valuescale)

    def _map_clone_to_input_cells(self, lat, lon, cellsize):
        # for the clone rows, then the clone columns: the input cell of each and whether it lies in that cell
        # a clone centre on the edge between two cells takes the right or lower one, as GDAL does
        nudge = 0.01 * min(cellsize, self.clone["cellsize"])
        # the margin absorbs coordinates stored as float32
        max_distance = 0.5 * cellsize + 0.25 * self.clone["cellsize"]
        cells = []
        # searchsorted needs ascending centres, so latitudes are negated
        for centres, targets in ((-lat, -self.clone["lat"]), (lon, self.clone["lon"])):
            centres = np.asarray(centres, dtype=np.float64)
            targets = np.asarray(targets, dtype=np.float64)
            index = np.searchsorted(0.5 * (centres[1:] + centres[:-1]), targets + nudge)
            cells += [index, np.abs(centres[index] - targets) < max_distance]
        return cells

    def _crop_to_clone(self, lat, lon, method, source):
        lat, lon = np.ma.getdata(lat), np.ma.getdata(lon)
        if lat[0] < lat[-1]:
            raise ValueError(f"{source}: latitudes must be descending")
        cellsize = float(lon[-1] - lon[0]) / (len(lon) - 1)
        # 1% margin for coordinates stored as float32
        if cellsize < 0.99 * self.clone["cellsize"]:
            raise ValueError(
                f"{source}: input cell size {cellsize} is finer than the clone cell size "
                f"{self.clone['cellsize']}; aggregating to the clone is not supported"
            )
        y, y_inside, x, x_inside = self._map_clone_to_input_cells(lat, lon, cellsize)
        if not (y_inside.any() and x_inside.any()):
            raise ValueError(f"{source}: input does not overlap the clone")

        pad = 1 if method == "bilinear" else 0
        yslice = slice(max(int(y[0]) - pad, 0), min(int(y[-1]) + 1 + pad, len(lat)))
        xslice = slice(max(int(x[0]) - pad, 0), min(int(x[-1]) + 1 + pad, len(lon)))
        return Crop(
            yslice,
            xslice,
            lat[yslice],
            lon[xslice],
            y - yslice.start,
            y_inside,
            x - xslice.start,
            x_inside,
        )

    def _regrid_to_clone(self, grid, method):
        if method == "bilinear":
            # clone cells outside the input cell centres become missing
            values = grid.values
            if not np.issubdtype(values.dtype, np.floating):
                values = values.astype(np.float64)
            values = np.ma.filled(values, np.nan)
            values = np.where(values == grid.fill_value, np.nan, values)
            interpolator = pyinterp.Grid2D(
                pyinterp.Axis(np.asarray(grid.crop.lon, dtype=np.float64)),
                pyinterp.Axis(np.asarray(grid.crop.lat[::-1], dtype=np.float64)),
                values[::-1].T,
            )
            clone_lon, clone_lat = np.meshgrid(self.clone["lon"], self.clone["lat"])
            result = pyinterp.bivariate(
                interpolator,
                clone_lon.ravel(),
                clone_lat.ravel(),
                num_threads=int(os.environ.get("PCRASTER_NR_WORKER_THREADS", 1)),
            )
            result = result.reshape(self.clone["rows"], self.clone["cols"])
            return pcr.numpy2pcr(pcr.Scalar, result, grid.fill_value)

        elif method == "nearest":
            # clone cells outside the input become missing
            # masked cells keep their fill value, which numpy2pcr turns into missing values
            values = np.ma.getdata(grid.values)
            _, _, _, _, y, y_inside, x, x_inside = grid.crop
            if not (
                np.array_equal(y, np.arange(values.shape[0]))
                and np.array_equal(x, np.arange(values.shape[1]))
            ):
                values = values.take(x, axis=1).take(y, axis=0)
            if not (y_inside.all() and x_inside.all()):
                # an integer type may not be able to hold the fill value
                values = values.astype(
                    np.float64 if grid.valuescale == pcr.Scalar else values.dtype
                )
                values[~y_inside, :] = grid.fill_value
                values[:, ~x_inside] = grid.fill_value
            return pcr.numpy2pcr(grid.valuescale, values, grid.fill_value)

        else:
            raise ValueError(f"unknown regridding method: {method}")
