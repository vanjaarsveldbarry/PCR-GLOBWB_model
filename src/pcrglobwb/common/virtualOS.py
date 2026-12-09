import calendar
import datetime
import functools
import logging

import netCDF4 as nc
import numpy as np
import pcraster as pcr
import pyinterp
import xarray as xr
import zarr
from osgeo import gdal

from pcrglobwb.common import basic_functions as bf

logger = logging.getLogger(__name__)

# global variables
MV = 1e20


def readUpstreamDischarge(
    ncFile,
    varName="automatic",
    dateInput=None,
    useDoy=None,
    LatitudeLongitude=True,
    specificFillValue=None,
):
    logger.debug(f"Reading Upstream Discharge: {ncFile}")
    lon = pcr.pcr2numpy(pcr.xcoordinate(pcr.boolean(1.0)), np.nan)[0, :]
    lat = np.sort(pcr.pcr2numpy(pcr.ycoordinate(pcr.boolean(1.0)), np.nan)[:, 0])

    ds = xr.open_dataset(ncFile, chunks="auto", engine="netcdf4")
    ds = ds.sel(time=dateInput).compute()
    ds = ds.reindex(lat=lat, lon=lon).sortby("lat", ascending=False)
    ds = ds.fillna(0.0)
    cropData = ds.discharge.values
    outPCR = pcr.numpy2pcr(pcr.Scalar, cropData, 0.0)
    ds.close()
    return outPCR


# netCDF names of PCR-GLOBWB variables that differ between files
_alternative_names = {
    "evapotranspiration": "referencePotET",
    "kc": "Cropcoefficient",
    "interceptCapInput": "Interceptioncapacity",
    "coverFractionInput": "Coverfraction",
    "fracVegCover": "vegetation_fraction",
    "minSoilDepthFrac": "minRootDepthFraction",
    "maxSoilDepthFrac": "maxRootDepthFraction",
    "arnoBeta": "arnoSchemeBeta",
}

# gridded files with a time axis stay open, by path
_open_files = {}


def hasVariable(path, varName):
    """Whether readPCRmapClone(path, varName=varName) finds the variable."""
    f = _open_files.get(path) or _GridFile(path)
    name = str(varName)
    alternative = _alternative_names.get(name)
    # explicit None test: `None in zarr_group` is True
    found = name in f.variables or (
        alternative is not None and alternative in f.variables
    )
    if path not in _open_files:
        f.close()
    return found


class _TimeAxis:
    def __init__(self, time):
        self.steps = np.asarray(time[:])
        if isinstance(time, nc.Variable):
            self.units = getattr(time, "units", None)
            calendar = getattr(time, "calendar", None)
        else:
            self.units = time.attrs.get("units")
            calendar = time.attrs.get("calendar")
        self.calendar = calendar or "standard"
        first, last = nc.num2date(self.steps[[0, -1]], self.units, self.calendar)
        self.firstYear = first.year
        self.lastYear = last.year
        # useDoy values for which a year outside the file falls back to its first or last year
        self.clampedToFileYears = (
            "yearly",
            "monthly",
            "daily_seasonal",
            "daily",
            "daily_per_monthly_file",
        )

    def index(self, dateInput, useDoy, source):
        """The step to read, and the date it was looked up for (None if not by date).

        useDoy:
        - "Yes": dateInput is the 1-based step number (a day of year or a month)
        - "month": the step of the date's month, in a file with 12 monthly steps
        - "yearly", "monthly": the step on 1 January, or on the first of the month
        - anything else: the step on the date itself
        Without dateInput the first step is read.
        """
        if dateInput is None:
            if len(self.steps) > 1:
                logger.warning(f"{source} has more than one time step; using the first")
            return 0, None
        if useDoy == "Yes":
            return int(dateInput) - 1, None

        date = dateInput
        if isinstance(date, str):
            date = datetime.datetime.strptime(date, "%Y-%m-%d")
        if useDoy == "month":
            return date.month - 1, date

        date = datetime.datetime(
            date.year,
            1 if useDoy == "yearly" else date.month,
            1 if useDoy in ("yearly", "monthly") else date.day,
        )
        if useDoy in self.clampedToFileYears:
            year = min(max(date.year, self.firstYear), self.lastYear)
            if year != date.year:
                date = date.replace(
                    year=year,
                    day=min(date.day, calendar.monthrange(year, date.month)[1]),
                )
                logger.warning(
                    f"{dateInput} is outside the years of {source}; using {date:%Y-%m-%d}"
                )
        return self._stepOn(date, useDoy, source), date

    def _stepOn(self, date, useDoy, source):
        # the steps must be increasing
        wanted = nc.date2num(date, self.units, self.calendar)
        i = int(np.searchsorted(self.steps, wanted))
        if i < len(self.steps) and self.steps[i] == wanted:
            return i

        # no step on the date: daily files and dates before the first step take the
        # next step, everything else the previous one
        if useDoy == "daily" or i == 0:
            if i == len(self.steps):
                raise ValueError(
                    f"{source} has no time step on or after {date:%Y-%m-%d}"
                )
        else:
            i -= 1
        logger.warning(
            f"{source} has no time step on {date:%Y-%m-%d}; "
            f"using {nc.num2date(self.steps[i], self.units, self.calendar)}"
        )
        return i


class _GridFile:
    """An open netCDF file or zarr store, with each clone cell mapped to its nearest cell."""

    def __init__(self, path):
        self.path = path
        if path.rstrip("/").endswith(".zarr"):
            self.dataset = None
            self.variables = zarr.open_group(path, mode="r")
        else:
            self.dataset = nc.Dataset(path)
            self.variables = self.dataset.variables

        names = ("lat", "lon")
        if "latitude" in self.variables:
            names = ("latitude", "longitude")
        self.lonLat = names[::-1]
        self.lat, self.lon = (
            np.asarray(self.variables[name][:], dtype=float) for name in names
        )

        clone = pcr.clone()
        cloneLat = clone.north() - (np.arange(clone.nrRows()) + 0.5) * clone.cellSize()
        cloneLon = clone.west() + (np.arange(clone.nrCols()) + 0.5) * clone.cellSize()
        # nearest cell of each regular axis, either direction; clone cells beyond
        # the axis get indices beyond it
        self.rows, self.cols = (
            (
                np.zeros(len(centres), dtype=int)
                if len(axis) == 1
                else np.rint((centres - axis[0]) / (axis[1] - axis[0])).astype(int)
            )
            for axis, centres in ((self.lat, cloneLat), (self.lon, cloneLon))
        )
        self.sameCells = bool(
            (np.diff(self.rows) == 1).all() and (np.diff(self.cols) == 1).all()
        )
        self.coversClone = (
            0 <= self.rows.min()
            and self.rows.max() < len(self.lat)
            and 0 <= self.cols.min()
            and self.cols.max() < len(self.lon)
        )

        self.time = None
        if "time" in self.variables:
            self.time = _TimeAxis(self.variables["time"])

    def close(self):
        if self.dataset is not None:
            self.dataset.close()

    def variableName(self, varName):
        """varName, its alternative name if the file has that, or the last gridded variable."""
        name = str(varName)
        if name == "automatic":
            shapes = (self.lat.shape + self.lon.shape, self.lon.shape + self.lat.shape)
            name = [
                n
                for n in self.variables
                if getattr(self.variables[n], "shape", ())[-2:] in shapes
            ][-1]
        alternative = _alternative_names.get(name)
        # explicit None test: `None in zarr_group` is True
        if alternative is not None and alternative in self.variables:
            name = alternative
        return name

    def fillValue(self, name, specificFillValue, bilinear):
        v = self.variables[name]
        if self.dataset is None:
            declared = (v.fill_value, MV)
        else:
            # bilinear reads fall back to MV instead of missing_value
            declared = (
                getattr(v, "_FillValue", None),
                MV if bilinear else getattr(v, "missing_value", None),
            )
        for fill in (specificFillValue, *declared):
            if fill is not None:
                return float(fill)
        raise ValueError(
            f"{self.path} ({name}) has neither _FillValue nor missing_value; "
            "give specificFillValue"
        )

    def read(self, name, timeIndex, bilinear):
        """One field on the clone grid; cells without a value hold the fill value or NaN."""
        v = self.variables[name]
        if self.dataset is None:
            dimensions = tuple(v.attrs.get("_ARRAY_DIMENSIONS", ()))
        else:
            dimensions = v.dimensions
        lonFirst = dimensions[-2:] == self.lonLat

        # bilinear interpolation needs the cells around the nearest ones too
        pad = int(bilinear)
        rows, cols = (
            slice(max(index.min() - pad, 0), min(index.max() + 1 + pad, size))
            for index, size in ((self.rows, len(self.lat)), (self.cols, len(self.lon)))
        )
        # dimensions before the grid: time, then any others at their first index
        leading = len(v.shape) - 2
        index = ((timeIndex or 0,) + (0,) * (leading - 1))[:leading]
        data = v[index + ((cols, rows) if lonFirst else (rows, cols))]
        if lonFirst:
            data = data.T

        if bilinear:
            # clone cells beyond the file become NaN
            data = self._interpolate(data, rows, cols)
        elif not self.coversClone:
            raise ValueError(f"{self.path} does not cover the clone")
        else:
            # under the mask netCDF4 leaves the stored values, i.e. the fill value
            data = np.ma.getdata(data)
            if not self.sameCells:
                data = data[np.ix_(self.rows - rows.start, self.cols - cols.start)]
        # numpy2pcr ignores strides
        return np.ascontiguousarray(data)

    @functools.cached_property
    def _cloneCells(self):
        cell = pcr.spatial(pcr.boolean(1))
        lat = pcr.pcr2numpy(pcr.ycoordinate(cell), np.nan)
        lon = pcr.pcr2numpy(pcr.xcoordinate(cell), np.nan)
        return lat.ravel().astype(float), lon.ravel().astype(float), lat.shape

    def _interpolate(self, data, rows, cols):
        # masked cells as NaN, so the interpolation next to them gives NaN
        mask = np.ma.getmaskarray(data)
        data = np.ma.getdata(data)
        if mask.any():
            data = np.where(mask, np.nan, data)

        lat = self.lat[rows]
        if lat[0] > lat[-1]:
            # pyinterp needs increasing axes
            lat, data = lat[::-1], data[::-1]
        grid = pyinterp.Grid2D(
            pyinterp.Axis(lat),
            pyinterp.Axis(self.lon[cols]),
            np.ascontiguousarray(data),
        )
        cloneLat, cloneLon, shape = self._cloneCells
        data = pyinterp.bivariate(grid, cloneLat, cloneLon, num_threads=1)
        return data.reshape(shape)


def writePCRmapToDir(v, outFileName, outDir):
    fullFileName = bf.getFullPath(outFileName, outDir)
    logger.debug(f"Writing a pcraster map to : {fullFileName}")
    pcr.report(v, fullFileName)


def readPCRmapClone(
    v,
    absolutePath=None,
    isLddMap=False,
    cover=None,
    isNomMap=False,
    varName="automatic",
    dateInput=None,
    useDoy=None,
    specificFillValue=None,
    bilinear=False,
):
    """v on the clone grid: a number, a PCRaster map, a netCDF file or a zarr store.

    None and "None" give None. Files on another grid than the clone take the value of
    the nearest cell; with bilinear (netCDF and zarr only) they are interpolated.
    dateInput and useDoy select the time step, see _TimeAxis.index.
    """
    if v is None or v == "None":
        return None

    try:
        PCRmap = pcr.spatial(pcr.scalar(float(v)))
    except ValueError:
        path = v if absolutePath is None else bf.getFullPath(v, absolutePath)
        # rstrip: getFullPath adds a trailing slash to directories such as zarr stores
        if path.rstrip("/").endswith((".nc4", ".nc", ".zarr")):
            f = _open_files.get(path) or _GridFile(path)
            name = f.variableName(varName)
            timeIndex, date = None, None
            if f.time is not None:
                _open_files[path] = f
                timeIndex, date = f.time.index(dateInput, useDoy, f"{path} ({name})")
            logger.debug(f"reading {name} from {path} at time index {timeIndex}")

            data = f.read(name, timeIndex, bilinear)
            fill = f.fillValue(name, specificFillValue, bilinear)

            # a file per month is done after its last day
            monthDone = (
                useDoy == "daily_per_monthly_file"
                and date is not None
                and (date + datetime.timedelta(days=1)).day == 1
            )
            if f.time is None or monthDone:
                _open_files.pop(path, None)
                f.close()
            PCRmap = pcr.numpy2pcr(pcr.Scalar, data, fill)
        else:
            source = gdal.Open(path)
            if source is None:
                raise FileNotFoundError(f"cannot open the map {path}")
            west, cellsize, _, north, _, _ = source.GetGeoTransform()
            grid = {
                "cellsize": cellsize,
                "rows": source.RasterYSize,
                "cols": source.RasterXSize,
                "xUL": west,
                "yUL": north,
            }
            # 6 significant digits, as much as some maps were written with
            clone = getCloneAttributes(arcDegree=False)
            if all(float(f"{clone[k]:.6g}") == float(f"{grid[k]:.6g}") for k in clone):
                PCRmap = pcr.readmap(path)
            else:
                # on another grid than the clone: the nearest cells
                integer = isLddMap or isNomMap
                clone = getCloneAttributes()
                east = clone["xUL"] + clone["cols"] * clone["cellsize"]
                south = clone["yUL"] - clone["rows"] * clone["cellsize"]
                warped = gdal.Warp(
                    "",
                    source,
                    format="MEM",
                    outputBounds=(clone["xUL"], south, east, clone["yUL"]),
                    xRes=clone["cellsize"],
                    yRes=clone["cellsize"],
                    outputType=gdal.GDT_Int32 if integer else gdal.GDT_Float32,
                )
                band = warped.GetRasterBand(1)
                PCRmap = pcr.numpy2pcr(
                    pcr.Nominal if integer else pcr.Scalar,
                    band.ReadAsArray(),
                    band.GetNoDataValue(),
                )

    if isLddMap:
        direction = pcr.scalar(PCRmap)
        valid = pcr.pcrand(direction > 0.0, direction < 10.0)
        PCRmap = pcr.ldd(pcr.ifthen(valid, PCRmap))
    if isNomMap:
        PCRmap = pcr.nominal(pcr.ifthen(pcr.scalar(PCRmap) > 0.0, PCRmap))
    if cover is not None:
        PCRmap = pcr.cover(PCRmap, cover)
    return PCRmap


def set_clone(cloneMapFileName=None):
    """Set the PCRaster clone for the whole process and return pcr.clone().

    - The first call with a clone map sets the clone.
    - Later calls with a map on the same grid change nothing (e.g. spin-up runs that
      rebuild the model).
    - Without a clone map the clone already set is returned; it raises if none is set.
    """

    def grid():
        # pcr.clone() follows later setclone calls, so its values are copied out
        c = pcr.clone()
        return c.nrRows(), c.nrCols(), c.cellSize(), c.west(), c.north()

    current_grid = grid()
    # pcr.clone() does not raise when no clone is set; it reports zero rows
    if current_grid[0] == 0:
        if cloneMapFileName is None:
            raise RuntimeError("no clone has been set to inherit; give a clone map")
        pcr.setclone(cloneMapFileName)
        logger.info(f"clone set from {cloneMapFileName}")
    elif cloneMapFileName is not None:
        pcr.setclone(cloneMapFileName)
        if grid() != current_grid:
            raise RuntimeError(
                f"the clone is already set to a different grid than {cloneMapFileName}"
            )
    return pcr.clone()


def getCloneAttributes(arcDegree=True):
    clone = pcr.clone()
    cellsize = clone.cellSize()
    if arcDegree:
        cellsize = round(cellsize * 360000.0) / 360000.0
    return {
        "cellsize": cellsize,
        "rows": clone.nrRows(),
        "cols": clone.nrCols(),
        "xUL": clone.west(),
        "yUL": clone.north(),
    }


def waterBalanceCheck(
    fluxesIn,
    fluxesOut,
    preStorages,
    endStorages,
    processName,
    dateStr,
    threshold=1e-5,
    landmask=None,
):
    """Returns the water balance for a list of input, output, and storage map files"""

    inMap = pcr.spatial(pcr.scalar(0.0))
    outMap = pcr.spatial(pcr.scalar(0.0))
    dsMap = pcr.spatial(pcr.scalar(0.0))

    for fluxIn in fluxesIn:
        inMap += fluxIn
    for fluxOut in fluxesOut:
        outMap += fluxOut
    for preStorage in preStorages:
        dsMap += preStorage
    for endStorage in endStorages:
        dsMap -= endStorage

    a, b, c = bf.getMinMaxMean(inMap + dsMap - outMap)
    if abs(a) > threshold or abs(b) > threshold:
        logger.warning(
            f"Water balance error {processName} on {dateStr}: "
            f"Min {a:f} Max {b:f} Mean {c:f}"
        )
