import calendar
import datetime
import logging

import netCDF4 as nc
import numpy as np

logger = logging.getLogger(__name__)


def time_index(f, varName, n_steps, dateInput, time_index_method):
    """Index of the time step to read from the input file f for dateInput."""
    label = f"{f.path} (variable: {varName})"

    if dateInput is None:
        if n_steps != 1:
            raise ValueError(
                f"{label} has {n_steps} time steps, but no date was given to select one"
            )
        return 0
    if isinstance(dateInput, str):
        date = datetime.datetime.strptime(dateInput, "%Y-%m-%d")
    else:
        date = dateInput
    if time_index_method == "climatology":
        # one time step per month, or per day of a year without 29 February, which
        # uses 28 February; the time stamps are ignored
        if n_steps == 12:
            return date.month - 1
        if n_steps == 365:
            day = 28 if (date.month, date.day) == (2, 29) else date.day
            return datetime.date(2001, date.month, day).timetuple().tm_yday - 1
        raise ValueError(
            f"{label} has {n_steps} time steps; a climatology needs 12 or 365"
        )

    # how much of the date the time stamp must match
    resolution = {"yearly": "year", "monthly": "month"}.get(time_index_method, "day")
    # for a date outside the years of the file, look in the nearest year of the file
    clamp_year = time_index_method in ("yearly", "monthly", "daily", "daily_seasonal")
    # without a matching time stamp, use the next time step instead of the previous one
    fall_forward = time_index_method == "daily"
    times, units, calendar_name, first_year, last_year = f.time_axis

    year, month, day = _truncated(date, resolution)
    if clamp_year and not first_year <= year <= last_year:
        year = min(max(year, first_year), last_year)
        if (month, day) == (2, 29) and not calendar.isleap(year):
            day = 28
        logger.warning(
            f"Date {dateInput} NOT available in {label}; "
            f"using {year}-{month:02d}-{day:02d} instead."
        )
    date = datetime.datetime(year, month, day)

    # the first time step on or after the date is the one to read if it matches
    index = int(np.searchsorted(times, nc.date2num(date, units, calendar_name)))
    if index < len(times):
        stamp = nc.num2date(times[index], units, calendar_name)
        if _truncated(stamp, resolution) == (year, month, day):
            logger.debug(f"Using time step {stamp} for {date:%Y-%m-%d}")
            return index

    # otherwise the next time step if there is one and it is asked for or there
    # is no previous one, else the previous time step
    use_next = index < len(times) and (index == 0 or fall_forward)
    if not use_next:
        index -= 1
    logger.warning(
        f"{label} has no time step for {date:%Y-%m-%d}; using the one "
        f"{'after' if use_next else 'before'} it instead: "
        f"{nc.num2date(times[index], units, calendar_name)}"
    )
    return index


def _truncated(date, resolution):
    if resolution == "year":
        return date.year, 1, 1
    if resolution == "month":
        return date.year, date.month, 1
    return date.year, date.month, date.day
