import logging
import math

import pcraster as pcr

logger = logging.getLogger(__name__)

# global variables
MV = 1e20
smallNumber = 1e-39

pi = math.pi


def writePCRmapToDir(v, outFileName, outDir):
    # v: input map file name or value; if the input map and the clone have different
    # grids, the map is resampled
    fullFileName = getFullPath(outFileName, outDir)
    logger.debug(f"Writing a pcraster map to : {fullFileName}")
    pcr.report(v, fullFileName)


def getFullPath(inputPath, absolutePath):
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
        or str(inputPath)[1:2] == ":"
        or inputPath.startswith("http")
    ):
        fullPath = str(inputPath)
    else:
        if absolutePath.endswith("/"):
            absolutePath = str(absolutePath)
        else:
            absolutePath = f"{absolutePath}/"
        fullPath = str(absolutePath) + str(inputPath)

    if not fullPath.endswith(suffix):
        fullPath = f"{fullPath}/"

    return fullPath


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
