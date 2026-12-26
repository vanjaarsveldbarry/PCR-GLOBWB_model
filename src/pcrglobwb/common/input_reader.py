import calendar
import datetime
import logging
import math
import os
import re
import shutil
import subprocess

import netCDF4 as nc
import numpy as np
import pcraster as pcr
import pyinterp.backends.xarray
import xarray as xr

from pcrglobwb.common import virtualOS as vos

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


def _with_year(date, year):
    if (
        date.day == 29
        and date.month == 2
        and calendar.isleap(date.year)
        and not calendar.isleap(year)
    ):
        return datetime.datetime(year, date.month, 28)
    return datetime.datetime(year, date.month, date.day)


def findLastYearInNCTime(ncTimeVariable):

    last_datetime = nc.num2date(
        ncTimeVariable[len(ncTimeVariable) - 1],
        ncTimeVariable.units,
        ncTimeVariable.calendar,
    )

    return last_datetime.year


def findFirstYearInNCTime(ncTimeVariable):

    first_datetime = nc.num2date(
        ncTimeVariable[0], ncTimeVariable.units, ncTimeVariable.calendar
    )

    return first_datetime.year


def _find_time_index(nctime, date, useDoy, ncFile, varName):
    requested = date
    if isinstance(date, str):
        date = datetime.datetime.strptime(date, "%Y-%m-%d")
    if useDoy == "yearly":
        date = datetime.datetime(date.year, 1, 1)
    elif useDoy == "monthly":
        date = datetime.datetime(date.year, date.month, 1)
    else:
        date = datetime.datetime(date.year, date.month, date.day)

    if useDoy in (
        "yearly",
        "monthly",
        "daily_seasonal",
        "daily",
        "daily_per_monthly_file",
    ):
        # if the desired year is not available, use the first or last available year
        first_year_in_nc_file = findFirstYearInNCTime(nctime)
        last_year_in_nc_file = findLastYearInNCTime(nctime)
        if date.year < first_year_in_nc_file:
            date = _with_year(date, first_year_in_nc_file)
            logger.warning(
                f"Date {requested} NOT available in {ncFile} (variable: {varName}); "
                f"using {date:%Y-%m-%d} instead."
            )
        if date.year > last_year_in_nc_file:
            date = _with_year(date, last_year_in_nc_file)
            logger.warning(
                f"Date {requested} NOT available in {ncFile} (variable: {varName}); "
                f"using {date:%Y-%m-%d} instead."
            )

    times = nctime[:]
    date_num = nc.date2num(date, nctime.units, nctime.calendar)
    idx = int(np.searchsorted(times, date_num))
    if idx < len(times):
        stamp = nc.num2date(times[idx], nctime.units, nctime.calendar)
        n_fields = {"yearly": 1, "monthly": 2}.get(useDoy, 3)
        if (stamp.year, stamp.month, stamp.day)[:n_fields] == (
            date.year,
            date.month,
            date.day,
        )[:n_fields]:
            logger.debug(f"Using time step {stamp} for {date:%Y-%m-%d}")
            return idx

    select = "after" if useDoy == "daily" or date_num < times[0] else "before"
    idx = int(nc.date2index(date, nctime, calendar=nctime.calendar, select=select))
    date_string = nc.num2date(times[idx], nctime.units, nctime.calendar)
    logger.warning(
        f"{ncFile} (variable: {varName}) has no time step for {date:%Y-%m-%d}; "
        f"using the one {select} it instead: {date_string}"
    )
    return idx


def _get_time_index(f, varName, dateInput, useDoy, ncFile):
    if dateInput is None:
        n_steps = f.variables[varName].shape[0]
        if n_steps != 1:
            raise ValueError(
                f"{ncFile} (variable: {varName}) has {n_steps} time steps, "
                "but no date was given to select one"
            )
        idx = 0
    elif useDoy == "Yes":
        # climatology index (1-based): day of year, or month for files with 12 values
        idx = int(dateInput) - 1
    elif useDoy == "month":
        date = dateInput
        if isinstance(date, str):
            date = datetime.datetime.strptime(date, "%Y-%m-%d")
        idx = int(date.month) - 1
    else:
        idx = _find_time_index(f.variables["time"], dateInput, useDoy, ncFile, varName)
    logger.debug(f"Using the time index {idx}")
    return idx


def isSameClone(attributeInput):
    # rounded to 6 significant digits: mapattr prints only 6, and it absorbs floating point drift in derived corners
    attributeClone = vos.getCloneAttributes(arcDegree=False)
    return all(
        float(f"{attributeClone[key]:.6g}") == float(f"{attributeInput[key]:.6g}")
        for key in attributeClone
    )


def getNetcdfGridAttributes(f):
    lat = f.variables["lat"]
    lon = f.variables["lon"]
    cellsize = float(lat[0] - lat[1])
    return {
        "cellsize": cellsize,
        "rows": len(lat),
        "cols": len(lon),
        "xUL": float(lon[0]) - 0.5 * cellsize,
        "yUL": float(lat[0]) + 0.5 * cellsize,
    }


def getPCRasterGridAttributes(mapFile):
    result = subprocess.run(
        ["mapattr", "-p", str(mapFile)], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Cannot read the map attributes of {mapFile} with mapattr: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    attributes = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            attributes[parts[0]] = parts[-1]
    return {
        "cellsize": float(attributes["cell_length"]),
        "rows": int(attributes["rows"]),
        "cols": int(attributes["columns"]),
        "xUL": float(attributes["xUL"]),
        "yUL": float(attributes["yUL"]),
    }


def gdalwarpPCR(input, output, tmpDir, isLddMap=False, isNominalMap=False):
    # 19 Mar 2013, Edwin H. Sutanudjaja; all input maps must be PCRaster maps
    # remove temporary files
    co = f"rm {tmpDir}*.*"
    cOut, err = subprocess.Popen(
        co, stdout=subprocess.PIPE, stderr=open(os.devnull), shell=True
    ).communicate()
    # convert files to tif
    co = f"gdal_translate -ot Float64 {input} {tmpDir}tmp_inp.tif"
    if isLddMap:
        co = f"gdal_translate -ot Int32 {input} {tmpDir}tmp_inp.tif"
    if isNominalMap:
        co = f"gdal_translate -ot Int32 {input} {tmpDir}tmp_inp.tif"
    cOut, err = subprocess.Popen(
        co, stdout=subprocess.PIPE, stderr=open(os.devnull), shell=True
    ).communicate()
    cloneAtt = vos.getCloneAttributes()
    xmin = cloneAtt["xUL"]
    ymin = cloneAtt["yUL"] - cloneAtt["rows"] * cloneAtt["cellsize"]
    xmax = cloneAtt["xUL"] + cloneAtt["cols"] * cloneAtt["cellsize"]
    ymax = cloneAtt["yUL"]
    xres = cloneAtt["cellsize"]
    yres = cloneAtt["cellsize"]
    te = f"-te {xmin} {ymin} {xmax} {ymax} "
    tr = f"-tr {xres} {yres} "
    co = (
        "gdalwarp "
        + te
        + tr
        + " "
        + str(tmpDir)
        + "tmp_inp.tif "
        + str(tmpDir)
        + "tmp_out.tif"
    )
    cOut, err = subprocess.Popen(
        co, stdout=subprocess.PIPE, stderr=open(os.devnull), shell=True
    ).communicate()
    co = f"gdal_translate -of PCRaster {tmpDir}tmp_out.tif {output}"
    cOut, err = subprocess.Popen(
        co, stdout=subprocess.PIPE, stderr=open(os.devnull), shell=True
    ).communicate()

    co = f"rm {tmpDir}tmp*.*"
    cOut, err = subprocess.Popen(
        co, stdout=subprocess.PIPE, stderr=open(os.devnull), shell=True
    ).communicate()


def _resolve_variable(f, varName):
    varName = str(varName)
    if varName == "automatic":
        for name in f.variables:
            if name not in f.dimensions and name not in (
                "lat",
                "lon",
                "latitude",
                "longitude",
            ):
                varName = name
    return varName


def _crop_to_clone(f):
    attributeInput = getNetcdfGridAttributes(f)
    if isSameClone(attributeInput):
        return 1, slice(None), slice(None)

    clone = vos.getCloneAttributes()
    cellsizeInput = attributeInput["cellsize"]
    factor = int(round(float(cellsizeInput) / float(clone["cellsize"])))
    if factor > 1:
        logger.debug(f"Resampling cell size {cellsizeInput} to {clone['cellsize']}")

    diffX = np.abs(f.variables["lon"][:] - (clone["xUL"] + 0.5 * cellsizeInput))
    xIdxSta = np.argmin(diffX)
    xIdxEnd = math.ceil(xIdxSta + clone["cols"] / factor)

    diffY = np.abs(f.variables["lat"][:] - (clone["yUL"] - 0.5 * cellsizeInput))
    yIdxSta = np.argmin(diffY)
    yIdxEnd = math.ceil(yIdxSta + clone["rows"] / factor)
    return factor, slice(yIdxSta, yIdxEnd), slice(xIdxSta, xIdxEnd)


class InputReader:
    """Reads model inputs onto the clone grid; netCDF files stay open between reads.

    The clone must be set before the first read and not change afterwards: the crop of
    each netCDF file is computed once.
    """

    def __init__(self, inputDir=None, tmpDir=None):
        self.inputDir = inputDir
        self.tmpDir = tmpDir
        self._files = {}
        self._crops = {}

    def read(
        self,
        v,
        varName="automatic",
        dateInput=None,
        useDoy=None,
        isLddMap=False,
        isNomMap=False,
        cover=None,
        specificFillValue=None,
    ):
        # v: netCDF file, PCRaster map, number or "None"; files on a different grid than the clone are resampled.
        # varName, dateInput, useDoy and specificFillValue apply to netCDF files only
        logger.debug(f"read file/value: {v}")

        is_netcdf = v.endswith(vos.netcdf_suffixes)
        if not is_netcdf and (varName != "automatic" or dateInput is not None):
            raise ValueError(
                f"{v} is not a netCDF file, but variable {varName} "
                f"and date {dateInput} were requested"
            )

        if v == "None":
            PCRmap = None
        elif re.match(r"[0-9.-]*$", v):
            PCRmap = pcr.spatial(pcr.scalar(float(v)))
        elif is_netcdf:
            PCRmap = self._read_netcdf(
                self._full_path(v), varName, dateInput, useDoy, specificFillValue
            )
        else:
            PCRmap = self._read_pcraster_map(self._full_path(v), isLddMap, isNomMap)

        # make sure the values have the correct type
        if isLddMap:
            PCRmap = pcr.ifthen(pcr.scalar(PCRmap) < 10.0, PCRmap)
        if isLddMap:
            PCRmap = pcr.ifthen(pcr.scalar(PCRmap) > 0.0, PCRmap)
        if isLddMap:
            PCRmap = pcr.ldd(PCRmap)
        if isNomMap:
            PCRmap = pcr.ifthen(pcr.scalar(PCRmap) > 0.0, PCRmap)
        if isNomMap:
            PCRmap = pcr.nominal(PCRmap)

        if cover is not None:
            PCRmap = pcr.cover(PCRmap, cover)

        return PCRmap

    def read_downscaled_meteo(
        self,
        ncFile,
        varName="automatic",
        dateInput=None,
        useDoy=None,
        specificFillValue=None,
    ):
        # interpolates bilinearly to the clone grid;
        # only works for square cells and if cellsizeClone <= cellsizeInput
        ncFile = self._full_path(ncFile)
        f = self._open(ncFile)
        varName = _resolve_variable(f, varName)
        logger.debug(f"reading variable: {varName} from the file: {ncFile}")
        idx = _get_time_index(f, varName, dateInput, useDoy, ncFile)

        attributeClone = vos.getCloneAttributes()
        cellsizeClone = attributeClone["cellsize"]
        rowsClone = attributeClone["rows"]
        colsClone = attributeClone["cols"]
        xULClone = attributeClone["xUL"]
        yULClone = attributeClone["yUL"]
        # attributes of the input (netCDF)
        cellsizeInput = f.variables["lat"][0] - f.variables["lat"][1]
        cellsizeInput = float(cellsizeInput)

        # needed in regridData2FinerGrid
        factor = 1
        factor = int(round(float(cellsizeInput) / float(cellsizeClone)))

        # crop to the clone map
        minX = min(abs(f.variables["lon"][:] - (xULClone + 0.5 * cellsizeInput)))
        xIdxSta = (
            int(
                np.where(
                    abs(f.variables["lon"][:] - (xULClone + 0.5 * cellsizeInput))
                    == minX
                )[0]
            )
            - 1
        )
        if xIdxSta == -1:
            xIdxSta = 0

        xIdxEnd = int(math.ceil((xIdxSta + 1) + colsClone / factor)) + 1

        minY = min(abs(f.variables["lat"][:] - (yULClone - 0.5 * cellsizeInput)))

        yIdxSta = (
            int(
                np.where(
                    abs(f.variables["lat"][:] - (yULClone - 0.5 * cellsizeInput))
                    == minY
                )[0]
            )
            - 1
        )

        yIdxEnd = int(math.ceil((yIdxSta + 1) + rowsClone / factor)) + 1

        # retrieve the data slice from the netCDF file

        if f.variables[varName].ndim == 4:
            logger.warning(f"{ncFile} ({varName}) is 4D; last two dims read as lat/lon")
            # file with an additional layer
            cropData = f.variables[varName][
                int(idx), 0, yIdxSta:yIdxEnd, xIdxSta:xIdxEnd
            ]
        else:
            # standard netCDF file
            cropData = f.variables[varName][int(idx), yIdxSta:yIdxEnd, xIdxSta:xIdxEnd]
        lon = pcr.pcr2numpy(pcr.xcoordinate(pcr.boolean(1.0)), np.nan)[0, :]
        lat = np.sort(pcr.pcr2numpy(pcr.ycoordinate(pcr.boolean(1.0)), np.nan)[:, 0])

        array = xr.DataArray(
            cropData,
            dims=["latitude", "longitude"],
            coords=dict(
                latitude=f.variables["lat"][yIdxSta:yIdxEnd],
                longitude=f.variables["lon"][xIdxSta:xIdxEnd],
            ),
        ).sortby("latitude")

        array = pyinterp.backends.xarray.Grid2D(array, geodetic=False)
        mx, my = np.meshgrid(lon, lat, indexing="ij")
        cropData = array.bivariate(
            coords=dict(longitude=mx.ravel(), latitude=my.ravel()), num_threads=1
        )
        cropData = cropData.reshape(mx.shape).T

        cropData = xr.DataArray(
            cropData,
            dims=["latitude", "longitude"],
            coords=dict(longitude=lon, latitude=lat),
        ).sortby("latitude", ascending=False)

        cropData = cropData.values
        if specificFillValue is not None:
            outPCR = pcr.numpy2pcr(pcr.Scalar, cropData, float(specificFillValue))
        else:
            fill_value = getattr(f.variables[varName], "_FillValue", vos.MV)
            outPCR = pcr.numpy2pcr(pcr.Scalar, cropData, float(fill_value))
        self._close_at_month_end(ncFile, dateInput, useDoy)
        return outPCR

    def has_variable(self, ncFile, varName):
        return str(varName) in self._open(self._full_path(ncFile)).variables

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()
        self._crops.clear()

    def _full_path(self, path):
        return path if self.inputDir is None else vos.getFullPath(path, self.inputDir)

    def _open(self, ncFile):
        # one handle per file: a second handle to a file that is still open intermittently fails (HDF error) on NFS
        if ncFile not in self._files:
            f = nc.Dataset(ncFile)
            if "latitude" in f.variables:
                f.variables["lat"] = f.variables["latitude"]
                f.variables["lon"] = f.variables["longitude"]
            self._files[ncFile] = f
        return self._files[ncFile]

    def _close_at_month_end(self, ncFile, dateInput, useDoy):
        if useDoy != "daily_per_monthly_file":
            return
        date = dateInput
        if isinstance(date, str):
            date = datetime.datetime.strptime(date, "%Y-%m-%d")
        if (date + datetime.timedelta(days=1)).day == 1:
            self._files.pop(ncFile).close()
            self._crops.pop(ncFile, None)

    def _crop(self, ncFile):
        # (resampling factor, lat slice, lon slice) of the clone within the file
        if ncFile not in self._crops:
            self._crops[ncFile] = _crop_to_clone(self._open(ncFile))
        return self._crops[ncFile]

    def _read_netcdf(self, ncFile, varName, dateInput, useDoy, specificFillValue):
        # only works for square cells and if cellsizeClone <= cellsizeInput
        f = self._open(ncFile)
        varName = _resolve_variable(f, varName)
        if varName not in f.variables and ALTERNATIVE_NAMES.get(varName) in f.variables:
            varName = ALTERNATIVE_NAMES[varName]
        logger.debug(f"reading variable: {varName} from the file: {ncFile}")

        var = f.variables[varName]
        if var.ndim == 2:
            if dateInput is not None:
                raise ValueError(
                    f"{ncFile} (variable: {varName}) has no time dimension, "
                    f"but date {dateInput} was requested"
                )
            leading_idx = ()
        else:
            leading_idx = (_get_time_index(f, varName, dateInput, useDoy, ncFile),)
            if var.ndim == 4:
                logger.warning(
                    f"{ncFile} ({varName}) is 4D; last two dims read as lat/lon"
                )
                leading_idx += (0,)

        factor, yslice, xslice = self._crop(ncFile)
        cropData = var[leading_idx + (yslice, xslice)]

        if specificFillValue is not None:
            fill_value = float(specificFillValue)
        else:
            fill_value = float(
                var._FillValue if hasattr(var, "_FillValue") else var.missing_value
            )
        outPCR = pcr.numpy2pcr(
            pcr.Scalar,
            vos.regridData2FinerGrid(factor, cropData, fill_value),
            fill_value,
        )
        self._close_at_month_end(ncFile, dateInput, useDoy)
        return outPCR

    def _read_pcraster_map(self, mapFile, isLddMap, isNomMap):
        if isSameClone(getPCRasterGridAttributes(mapFile)):
            return pcr.readmap(mapFile)

        if self.tmpDir is None:
            raise ValueError(f"{mapFile} must be resampled, but no tmpDir was given")
        output = f"{self.tmpDir}temp.map"
        gdalwarpPCR(mapFile, output, self.tmpDir, isLddMap, isNomMap)
        PCRmap = pcr.readmap(output)
        if os.path.isdir(self.tmpDir):
            shutil.rmtree(self.tmpDir)
        os.makedirs(self.tmpDir)
        return PCRmap
