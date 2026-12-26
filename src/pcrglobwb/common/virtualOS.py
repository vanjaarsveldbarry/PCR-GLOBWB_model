import logging
import math

import numpy as np
import pcraster as pcr
import xarray as xr
import zarr

logger = logging.getLogger(__name__)

# global variables
MV = 1e20
smallNumber = 1e-39

pi = math.pi

# netCDF file suffixes that can be used
netcdf_suffixes = (".nc4", ".nc")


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
    outPCR = pcr.numpy2pcr(
        pcr.Scalar, regridData2FinerGrid(1, cropData, float(0)), float(0)
    )
    ds.close()
    return outPCR


def readDownscalingZarr(
    ncFile,
    dateInput=None,
    useDoy=None,
    LatitudeLongitude=True,
    specificFillValue=None,
):
    f = zarr.convenience.open(ncFile)

    keys = sorted(f.keys())

    yRef = "lat"
    xRef = "lon"
    if LatitudeLongitude:
        if "latitude" in keys:
            yRef = "latitude"
        if "longitude" in keys:
            xRef = "longitude"

    dims = ["time", xRef, yRef]
    varName = [item for item in keys if item not in dims][0]

    attributeClone = getCloneAttributes()
    cellsizeClone = attributeClone["cellsize"]
    rowsClone = attributeClone["rows"]
    colsClone = attributeClone["cols"]
    xULClone = attributeClone["xUL"]
    yULClone = attributeClone["yUL"]
    # attributes of the input (netCDF)
    cellsizeInput = f[yRef][0] - f[yRef][1]
    cellsizeInput = float(cellsizeInput)

    factor = int(round(float(cellsizeInput) / float(cellsizeClone)))
    diffX = np.abs(f[xRef][:] - (xULClone + 0.5 * cellsizeInput))
    xIdxSta = np.argmin(diffX)
    xIdxEnd = math.ceil(xIdxSta + colsClone / factor)
    xslice = slice(xIdxSta, xIdxEnd)

    diffY = np.abs(f[yRef][:] - (yULClone - 0.5 * cellsizeInput))
    yIdxSta = np.argmin(diffY)
    yIdxEnd = math.ceil(yIdxSta + rowsClone / factor)
    yslice = slice(yIdxSta, yIdxEnd)

    timeID = dateInput - 1

    cropData = f[varName].get_basic_selection((timeID, xslice, yslice))[:]
    cropData = np.nan_to_num(cropData).T

    lon = pcr.pcr2numpy(pcr.xcoordinate(pcr.boolean(1.0)), np.nan)[0, :]
    lat = pcr.pcr2numpy(pcr.ycoordinate(pcr.boolean(1.0)), np.nan)[:, 0]
    cropData = xr.DataArray(
        cropData,
        dims=["latitude", "longitude"],
        coords=dict(longitude=lon, latitude=lat),
    ).sortby("latitude", ascending=False)

    cropData = cropData.values
    # convert to a PCRaster object
    if specificFillValue is not None:
        outPCR = pcr.numpy2pcr(pcr.Scalar, cropData, float(specificFillValue))
    else:
        fill_value = f[varName].fill_value
        if fill_value is None:
            fill_value = MV
        outPCR = pcr.numpy2pcr(pcr.Scalar, cropData, float(fill_value))

    return outPCR


def writePCRmapToDir(v, outFileName, outDir):
    # v: input map file name or value; if the input map and the clone have different
    # grids, the map is resampled
    fullFileName = getFullPath(outFileName, outDir)
    logger.debug(f"Writing a pcraster map to : {fullFileName}")
    pcr.report(v, fullFileName)


def getFullPath(inputPath, absolutePath, completeFileName=True):
    # 19 Mar 2013, Edwin H. Sutanudjaja: get the full absolute path of a folder or file

    inputPath = str(inputPath).replace("\\", "/")
    absolutePath = str(absolutePath).replace("\\", "/")

    # suffixes that can be used
    suffix = (
        "/",
        "_",
        ".nc4",
        ".map",
        ".nc",
        ".dat",
        ".txt",
        ".asc",
        ".ldd",
        ".tbl",
        ".001",
        ".002",
        ".003",
        ".004",
        ".005",
        ".006",
        ".007",
        ".008",
        ".009",
        ".010",
        ".011",
        ".012",
    )

    if (
        inputPath.startswith("/")
        or str(inputPath)[1] == ":"
        or inputPath.startswith("http")
    ):
        fullPath = str(inputPath)
    else:
        if absolutePath.endswith("/"):
            absolutePath = str(absolutePath)
        else:
            absolutePath = f"{absolutePath}/"
        fullPath = str(absolutePath) + str(inputPath)

    if completeFileName:
        if fullPath.endswith(suffix):
            fullPath = str(fullPath)
        else:
            fullPath = f"{fullPath}/"

    return fullPath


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


def getMapTotal(mapFile):
    """outputs the sum of all values in a map file"""

    total, valid = pcr.cellvalue(pcr.maptotal(mapFile), 1)
    return total


def getMinMaxMean(mapFile, ignoreEmptyMap=False):
    mn = pcr.cellvalue(pcr.mapminimum(mapFile), 1)[0]
    mx = pcr.cellvalue(pcr.mapmaximum(mapFile), 1)[0]
    nrValues = pcr.cellvalue(pcr.maptotal(pcr.scalar(pcr.defined(mapFile))), 1)[0]
    if nrValues == 0.0 and ignoreEmptyMap:
        logger.warning("map is empty")
        return 0.0, 0.0, 0.0
    elif nrValues == 0.0 and not ignoreEmptyMap:
        logger.warning("map is empty")
        return 0.0, 0.0, 0.0
    else:
        return mn, mx, getMapTotal(mapFile) / nrValues


def getMapVolume(mapFile, cellareaFile):
    """returns the sum of all grid cell values"""
    volume = mapFile * cellareaFile
    return getMapTotal(volume) / 1


def secondsPerDay():
    return float(3600 * 24)


def getValDivZero(x, y, y_lim=smallNumber, z_def=0.0):
    # division that may involve a zero denominator, in which case a default value is used:
    # x/y = z if y > y_lim, and z_def (zero by default) if y <= y_lim, where y_lim -> 0
    return pcr.ifthenelse(y > y_lim, x / pcr.max(y_lim, y), z_def)


def fillWithWindowAverage(map, windowLengths, mask):
    # window lengths are in map units (degrees on a geographic clone)
    # filling stops once every mask cell is defined: values inside the mask
    # match the unmasked result, cells outside it may stay MV
    for windowLength in windowLengths:
        defined = pcr.scalar(pcr.defined(map))
        if pcr.cellvalue(pcr.mapmaximum(defined), 1)[0] == 0:
            break
        defined = pcr.ifthen(mask, defined)
        minDefined, valid = pcr.cellvalue(pcr.mapminimum(defined), 1)
        if not valid or minDefined == 1:
            break
        map = pcr.cover(map, pcr.windowaverage(map, windowLength))
    return map


def regridData2FinerGrid(rescaleFac, coarse, MV):
    if rescaleFac == 1:
        return coarse
    nr, nc = np.shape(coarse)

    fine = (
        np.zeros(nr * nc * rescaleFac * rescaleFac).reshape(
            nr * rescaleFac, nc * rescaleFac
        )
        + MV
    )

    ii = -1
    nrF, ncF = np.shape(fine)
    for i in range(0, nrF):
        if i % rescaleFac == 0:
            ii += 1
        fine[i, :] = coarse[ii, :].repeat(rescaleFac)

    return fine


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

    a, b, c = getMinMaxMean(inMap + dsMap - outMap)
    if abs(a) > threshold or abs(b) > threshold:
        logger.warning(
            f"Water balance error {processName} on {dateStr}: "
            f"Min {a:f} Max {b:f} Mean {c:f}"
        )


def deg2rad(a):

    return a * pi / 180.0


def rad2deg(a):

    return a * 180.0 / pi
