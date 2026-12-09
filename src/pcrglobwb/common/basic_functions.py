import calendar
import datetime
import logging
import math
import sys
from copy import deepcopy

import numpy as np
import pcraster as pcr

logger = logging.getLogger(__name__)

smallNumber = 1e-39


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


def deg2rad(a):

    return a * math.pi / 180.0


def rad2deg(a):

    return a * 180.0 / math.pi


def get_weights_from_dates(dates):

    # weights of the time increments of dates over the total length; input is a
    # sequence of dates (list, numpy array), output is a dictionary with the dates
    # as keys

    seq_type = type(dates)

    d = deepcopy(dates)

    if seq_type == list:
        d = np.array(d)

    # flatten and sort the dates
    d = d.ravel()
    d.sort()

    w = np.zeros(d.size)

    # add a final date
    d = np.append(d, datetime.datetime(d[0].year + 1, d[0].month, d[0].day))

    # iterate over the weights to get the date differences
    delta_d = d[-1] - d[0]
    for ix in range(w.size):

        w[ix] = (d[ix + 1] - d[ix]) / delta_d

    # cast the weights to the desired type
    if seq_type == list:
        w = w.tolist()

    return {d[ix]: w[ix] for ix in range(len(w))}


def get_julian_daynumber(date):

    # integer julian day number of a date

    return int((date - datetime.datetime(date.year, 1, 1)).days)


def match_date_by_julian_number(date, dates, within_same_month=True):
    """
    Output:
    =======
match_date_by_julian_number: function that allows for date substitution in the water management \
module.

    Input:
    ======
    date:                   date provided;
    dates:                  array of available dates to which the provided
                            dates should be matched;
    date_selection_method:  date selection method, default value is 'exact';
                            can be 'exact', 'before', or 'after'.

    Output:
    =======
    date_index:             date index matching the sought date to the av-
                            ailable dates;
    matched_date:           the date in the available dates that matches the
                            date index;
    message_str:            message string on the date selction for subsequent
                            logging.

"""

    message_str = ""

    julian_day = get_julian_daynumber(date)
    month = date.month
    year = date.year

    if isinstance(dates, list):
        dates = np.array(dates)

    julian_days = np.zeros(dates.shape, dtype=int)
    months = np.zeros(dates.shape, dtype=int)
    years = np.zeros(dates.shape, dtype=int)
    ix = 0
    for sdate in dates:
        julian_days[ix] = get_julian_daynumber(sdate)
        months[ix] = sdate.month
        years[ix] = sdate.month
        ix = ix + 1

    ixs = np.arange(dates.size, dtype=int)
    ixs.shape = dates.shape

    devs = np.abs(julian_days - julian_day)

    if within_same_month and np.any(months == month):
        mask = months == month
    else:
        mask = months != 13
        if within_same_month:
            message_str = (
                f"; Warning: month {month} is not present in the provided dates"
            )

    if year in years:
        mask = mask & (years == year)

    # halt if the mask selects nothing
    if np.size(devs[mask]) > 0:

        devs = devs[mask]
        ixs = ixs[mask]

        min_dev = devs.min()
        date_index = int(ixs[devs == min_dev][0])

    matched_date = dates[date_index]
    message_str = str.join(
        "",
        (
            f"date {date} is matched with {matched_date} in the available dates",
            message_str,
        ),
    )

    return date_index, matched_date, message_str


def is_last_day_month(date):
    """returns if it is thelast of of the month"""
    today = date.day
    last_day = calendar.monthrange(date.year, date.month)[1]
    return today == last_day


def convert_string_to_list(s, separators=[",", ";"]):
    """

convert_string_to_list: function that converts a string with separators into \
a (nested) list.

"""

    if not isinstance(s, str):

        sys.exit("function requires a string to split it in smaller parts")

    result_list = [s]
    sep_level = 0

    while len(separators) > 0:

        separator = separators.pop()

        # split each entry into sub-levels
        for ix in range(len(result_list)):
            ss = result_list[ix]
            result_list[ix] = ss.split(sep=separator)

        # avoid nesting the first list
        if sep_level == 0:
            result_list = result_list[0][:]

        sep_level = sep_level + 1

    return result_list


def convert_string_to_input(val_str, ftype, **kwargs):

    separators = [","]

    if not isinstance(ftype, type):
        raise TypeError(f"data type {ftype} is not a data type")

    value = None

    if val_str is None or val_str.lower() == "none":
        value = None

    elif ftype == bool:

        if val_str.lower() == "true":
            value = True
        else:
            value = False

    else:
        # test whether the value is a list
        possible_list = False

        for separator in separators:

            possible_list = possible_list or separator in val_str

        if possible_list:

            value = convert_string_to_list(val_str, separators)

            # convert every entry to the right data type
            for ix in range(len(value)):
                value[ix] = ftype(value[ix])

            logger.warning("include additional separators and data type conversion!")

        else:

            # single entry
            try:
                value = ftype(val_str)
            except ValueError:
                raise ValueError(
                    f"{val_str!r} cannot be converted to {ftype.__name__}"
                ) from None
    return value
