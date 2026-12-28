# TODO: update the initial conditions to inherit warm states during spin-up
# TODO: make sure non-included components are not updated and initial settings remain consistent

import logging
import os
import sys
from copy import deepcopy

import pcraster as pcr

from pcrglobwb.common.virtualOS import match_date_by_julian_number
from pcrglobwb.qualloc import qualloc_variable_list as variable_attr
from pcrglobwb.qualloc.file_handler import compose_filename, file_is_nc, read_file_entry
from pcrglobwb.qualloc.netCDF_recipes import get_nc_dates, netCDF_output_handler

logger = logging.getLogger(__name__)

NoneType = type(None)

# initial conditions of the water quality module; all others belong to water management
water_quality_constituents = ("temperature", "organic", "salinity", "pathogen")

pcrFieldType = pcr._pcraster.Field

# data types used to initialize the netCDF output files
datatypes = {
    "Scalar": "f8",
    "Nominal": "i4",
    "Boolean": "b",
    "Ordinal": "f4",
    "Directional": "f8",
    "Ldd": "b",
}


def test_timed_netcdf(filename, path="", time_interval_days=365):

    # test whether the file is a timed netCDF file and what its temporal spacing is

    timed_netcdf = False
    nc_dates = []

    filename, file_exists = compose_filename(filename, path)

    if file_is_nc(filename) and file_exists:

        # netCDF file: get the dates
        nc_dates = get_nc_dates(filename)

        # decide on the content
        for ix in range(1, len(nc_dates)):

            delta_time = (nc_dates[ix] - nc_dates[ix - 1]).days

            timed_netcdf = timed_netcdf or (delta_time < time_interval_days)

    return timed_netcdf, nc_dates


def get_initial_conditions(
    iniItems, clone_attributes, date, ini_identifiers=["_ini"], files_to_exclude=[]
):
    """

get_initial_conditions: function to read the initial conditions that can be \
found in the model configuration file at the start of the model run.
The quallocOptions section of the ini file is read and entries that are identified \
by the appropriate suffix are added to a dictionary in this class with the \
appropriate key and value pairs.

    Input:
    ======
    iniItems               : PCR-GLOBWB configuration; values are strings that
                            can refer to files with spatio-temporal input or
                            (alpha)numerical values;
    clone_attributes       : clone attributes that define the area of interest;
    date:                   start date of the simulation which is used to find,
                            if relevant, the necessary temporal information in
                            the file;
    ini_identifiers        : list of possible suffixes identifying spinup values
                            in the model configuration object; input is optional
                            and the default identifier is '_ini', which should
                            be added to the key identifier, e.g.
                            soil_moisture_ini.
    files_to_exclude       : list of files in the configuration file that must
                            be disregarded as initial conditions will be not be used

    Output:
    =======
    initial_conditions:     this is the copy of the model configuration with
                            the relevant info copied. Note that this can be
                            created at the start of the simulation with cold
                            states or reconstituted at the end of the
                            simulation with warm states.

"""

    # check the ini_identifiers (only used in the init section)
    for ini_identifier in ini_identifiers:
        ix = ini_identifiers.index(ini_identifier)
        if ini_identifier[0] != "_":
            ini_identifiers[ix] = str.join("", ("_", ini_identifier))

    # initialize the initial conditions
    initial_conditions = {}

    # process the key-value pairs identified as initial settings
    for key, entry in iniItems.quallocOptions.items():

        if len(key) > 4 and key not in files_to_exclude:

            suffix = key[-4:]
            if suffix in ini_identifiers:

                # the variable name in the netCDF file equals the name in the configuration file
                variablename = key[:-4]
                section_name = (
                    "water_quality"
                    if variablename.endswith(water_quality_constituents)
                    else "water_management"
                )

                # add the section as an empty dictionary if not yet present
                if section_name not in initial_conditions:
                    initial_conditions[section_name] = {}

                # decide how to process the data
                timed_netcdf, nc_dates = test_timed_netcdf(
                    entry, iniItems.globalOptions["inputDir"]
                )

                if len(nc_dates) == 0:
                    nc_dates = [date]

                # a single field or a time series
                if timed_netcdf:

                    # time series: a dictionary of dates and values

                    initial_conditions[section_name][variablename] = {}

                    for nc_date in nc_dates:
                        value = read_file_entry(
                            filename=entry,
                            variablename=variablename,
                            inputpath=iniItems.globalOptions["inputDir"],
                            clone_attributes=clone_attributes,
                            date=nc_date,
                            date_selection_method="exact",
                            allow_year_substitution=True,
                        )

                        initial_conditions[section_name][variablename][nc_date] = value

                else:

                    date_selection_method = "before"
                    allow_year_substitution = True

                    if nc_dates[-1] >= date:
                        nc_date = nc_dates[-1]
                    else:
                        nc_date = date

                    value = read_file_entry(
                        filename=entry,
                        variablename=variablename,
                        inputpath=iniItems.globalOptions["inputDir"],
                        clone_attributes=clone_attributes,
                        date=nc_date,
                        date_selection_method=date_selection_method,
                        allow_year_substitution=allow_year_substitution,
                    )
                    # add the value under the reduced key
                    initial_conditions[section_name][variablename] = value

                value = initial_conditions[section_name][variablename]
                if isinstance(value, NoneType):
                    raise RuntimeError(
                        f"failed to read initial conditions for {variablename} on {date}"
                    )
                if not isinstance(value, (pcrFieldType, dict)):
                    raise RuntimeError(
                        f"initial condition {variablename} of {section_name} cannot be read"
                    )
                logger.info(
                    f"initial conditions for {variablename} on {date} successfully read"
                )

    return initial_conditions


def get_initial_condition_as_timed_dict(
    initial_condition,
    dates,
    missing_value=None,
    cover_value=None,
    pcr_data_func=pcr.scalar,
    message_str="",
):
    """
get_initial_condition_as_timed_dict: function that checks whether the provided \
initial condition is a dictionary with dates as key; if not, a new timed \
dictionary is created; if it is timed, a selection based on the best possible \
date is generated.

    Input:
    ======
    initial_condition:          initial condition, expected to be a dictionary
                                with dates as keys and PCRaster fields as values;
                                in case, it is not, it can be cast as such
                                starting from None, a non-spatial value or a
                                single PCRaster field.
    dates:                      a sequence of dates in datetime format;
    missing_value:              a value that is used to create missing values
                                if the initial condition is a None type; default
                                is None, in which case the application of the
                                missing value is ignored, except whe the init-
                                ial condition is a None type and a value of
                                zero is used; missing value removal occurs
                                before the spatial field is covered;
    cover_value:                value that is applied to cover any missing
                                values; default is None, in which case missing
                                values are not covered;
    pcr_data_func:              PCRaster function that sets the data type,
                                default is scalar;
    message_str:                message_str that is used as a basis to log
                                the changes made; default is an empty string.

    Output:
    =======
    initial_condition:          a dictionary of the initial condition with dates
                                as keys and PCRaster fields as values.

"""
    # convert the initial condition to a dictionary if it is not one
    if not isinstance(initial_condition, dict):

        value = deepcopy(initial_condition)
        initial_condition = {dates[0]: value}

    available_dates = sorted(initial_condition)

    initial_condition_dict = {}

    if message_str:
        logger.info(message_str)

    for date in dates:

        _, matched_date, matched_str = match_date_by_julian_number(
            date, available_dates
        )
        logger.info(matched_str)

        value = initial_condition[matched_date]

        if isinstance(value, NoneType):
            logger.info("initial condition contains a NoneType")
            if isinstance(missing_value, NoneType):
                missing_value = 0
                logger.info("missing value is not defined, reset to zero")
            value = pcr.spatial(pcr_data_func(missing_value))

        if not isinstance(value, pcrFieldType):
            try:
                value = pcr.spatial(pcr_data_func(value))
            except Exception as err:
                raise TypeError(
                    f"{value} cannot be converted to a PCRaster field"
                ) from err
            logger.info("initial condition is set from non-spatial information")

        if not value.isSpatial():
            value = pcr.spatial(value)

        value = pcr_data_func(value)

        if not isinstance(missing_value, NoneType):
            value = pcr.ifthen(value != pcr_data_func(missing_value), value)

        if not isinstance(cover_value, NoneType):
            value = pcr.cover(value, pcr_data_func(cover_value))

        initial_condition[matched_date] = value
        initial_condition_dict[date] = value

    return initial_condition_dict


class qualloc_report_initial_conditions:
    """
qualloc_report_initial_conditions: class that can be used to report the initial \
conditions as netCDF dependent whether they are single PCRaster fields or \
dictionaries with the dates provided.
"""

    def __init__(self, iniItems, initial_conditions, model_flags):

        # reporting of the initial conditions, combining reports in different formats

        logger.info("Initializing reporting of initial conditions.")

        self.statespath = iniItems.endStateDir

        self.nc_handler = netCDF_output_handler(iniItems)

        modules = list(initial_conditions)
        self.variablenames = {
            module: list(initial_conditions[module]) for module in modules
        }

    def report(self, date, initial_conditions):
        """
        report: function to report recursively the initial conditions as netCDF files.
        """

        self.nc_handler.close_cache()

        date_str = f"_{date.year}-{date.month:02d}-{date.day:02d}"

        for module, variablenames in self.variablenames.items():

            for variablename in variablenames:
                logger.debug(
                    f"Creating netCDF output file for initial condition {variablename} for {module}"
                )

                ncfilename = os.path.join(
                    self.statespath, str.join("", (variablename, date_str, ".nc"))
                )

                self.nc_handler.initialize_nc_variable(
                    ncfilename=ncfilename,
                    variablename=variablename,
                    variable_units=variable_attr.netcdf_units[variablename],
                    is_spatial=variable_attr.netcdf_is_timed[variablename],
                    is_temporal=variable_attr.netcdf_is_spatial[variablename],
                    long_name=variable_attr.netcdf_long_name[variablename],
                    standard_name=variable_attr.netcdf_standard_name[variablename],
                    datatype=datatypes[str(variable_attr.pcr_datatype[variablename])],
                )

        for module, variablenames in self.variablenames.items():

            for variablename in variablenames:

                ncfilename = os.path.join(
                    self.statespath, str.join("", (variablename, date_str, ".nc"))
                )

                if isinstance(initial_conditions[module][variablename], dict):

                    dates = list(initial_conditions[module][variablename])
                    dates.sort()
                    values = []
                    for dt in dates:
                        values.append(initial_conditions[module][variablename][dt])

                elif isinstance(initial_conditions[module][variablename], pcrFieldType):

                    dates = [date]
                    values = [initial_conditions[module][variablename]]

                else:
                    sys.exit(
                        f"initial conditions of type {type(initial_conditions[module][variablename])} cannot be used"
                    )

                # write the information to the netCDF file
                for dt in dates:

                    self.nc_handler.add_data_to_netCDF(
                        ncfilename=ncfilename,
                        variablename=variablename,
                        variable_array=pcr.pcr2numpy(
                            values[dates.index(dt)],
                            self.nc_handler.default_fill_value,
                        ),
                        is_timed=variable_attr.netcdf_is_spatial[variablename],
                        dates=[dt],
                    )

                logger.debug(
                    f"Information written for initial condition {variablename} for {module}"
                )

        logger.info(f"Reported initial conditions for {date}")

    def close(self):

        self.nc_handler.close_cache()
