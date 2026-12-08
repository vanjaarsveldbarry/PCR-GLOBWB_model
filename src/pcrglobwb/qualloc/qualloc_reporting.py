import logging
import os
import sys

import pcraster as pcr

from pcrglobwb.qualloc import qualloc_variable_list as variable_attr

logger = logging.getLogger(__name__)


pcrFieldType = pcr.Field

# data types used to initialize the netCDF output files
datatypes = {
    "Scalar": "f8",
    "Nominal": "i4",
    "Boolean": "b",
    "Ordinal": "f4",
    "Directional": "f8",
    "Ldd": "b",
}


class qualloc_report_initial_conditions:
    """
qualloc_report_initial_conditions: class that can be used to report the initial \
conditions as netCDF dependent whether they are single PCRaster fields or \
dictionaries with the dates provided.
"""

    def __init__(
        self,
        statespath,
        overwrite_initial_conditions,
        nc_handler,
        initial_conditions,
        model_flags,
    ):

        # reporting of the initial conditions, combining reports in different formats

        logger.info("Initializing reporting of initial conditions.")

        self.statespath = statespath
        self.overwrite_initial_conditions = overwrite_initial_conditions
        self.initialize_netcdfs = True

        self.nc_handler = nc_handler

        modules = list(initial_conditions)
        self.variablenames = {
            module: list(initial_conditions[module]) for module in modules
        }

    def report(self, date, initial_conditions):
        """
        report: function to report recursively the initial conditions as netCDF files.
        """

        # delete the initial conditions if overwrite is True
        if self.overwrite_initial_conditions and len(self.nc_handler.cache) > 0:

            # close the cache if the files must be overwritten
            self.nc_handler.close_cache()

            # recreate the netCDF files
            self.initialize_netcdfs = True

        date_str = f"_{date.year}-{date.month:02d}-{date.day:02d}"

        if self.initialize_netcdfs:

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
                        datatype=datatypes[
                            str(variable_attr.pcr_datatype[variablename])
                        ],
                    )

            self.initialize_netcdfs = False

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

                    elif isinstance(
                        initial_conditions[module][variablename], pcrFieldType
                    ):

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
