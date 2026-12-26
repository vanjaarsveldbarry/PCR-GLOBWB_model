import datetime
import logging

import hdf5plugin  # noqa: F401  registers zstd and other HDF5 filters
import netCDF4 as nc
import numpy as np
import pcraster as pcr

from pcrglobwb.common import virtualOS as vos

logger = logging.getLogger(__name__)

# shared by all PCR2netCDF instances, because each spin-up year recreates the same files
_open_files = {}


def close_open_files():
    while _open_files:
        _, rootgrp = _open_files.popitem()
        rootgrp.close()


class PCR2netCDF:

    def __init__(self, iniItems, specificAttributeDictionary=None):

        cloneMap = pcr.boolean(1.0)

        # latitudes and longitudes
        self.latitudes = np.unique(pcr.pcr2numpy(pcr.ycoordinate(cloneMap), vos.MV))[
            ::-1
        ]
        self.longitudes = np.unique(pcr.pcr2numpy(pcr.xcoordinate(cloneMap), vos.MV))

        # let users decide the latitude order
        self.netcdf_y_orientation_follow_cf_convention = False
        if (
            "netcdf_y_orientation_follow_cf_convention" in iniItems.reportingOptions
            and iniItems.reportingOptions["netcdf_y_orientation_follow_cf_convention"]
            == "True"
        ):
            self.netcdf_y_orientation_follow_cf_convention = True
            self.latitudes = np.unique(pcr.pcr2numpy(pcr.ycoordinate(cloneMap), vos.MV))

        # general netCDF attributes from the ini file
        self.set_general_netcdf_attributes(iniItems, specificAttributeDictionary)

        self.format = "NETCDF4"
        self.compression = None
        self.complevel = 4
        if "formatNetCDF" in iniItems.reportingOptions:
            self.format = str(iniItems.reportingOptions["formatNetCDF"])
        if "compression" in iniItems.reportingOptions:
            if iniItems.reportingOptions["compression"] != "None":
                self.compression = iniItems.reportingOptions["compression"]
        # older ini files only switch zlib on or off
        elif iniItems.reportingOptions.get("zlib") == "True":
            self.compression = "zlib"
        if "complevel" in iniItems.reportingOptions:
            self.complevel = int(iniItems.reportingOptions["complevel"])

        compression = (
            f"{self.compression} (level {self.complevel})"
            if self.compression
            else "none"
        )
        logger.info(f"netCDF output: format {self.format}, compression {compression}")

        # use the attributes given in the ini section 'specific_attributes_for_netcdf_output_files'
        if "specific_attributes_for_netcdf_output_files" in iniItems.allSections:
            for key in iniItems.specific_attributes_for_netcdf_output_files:

                self.attributeDictionary[key] = (
                    iniItems.specific_attributes_for_netcdf_output_files[key]
                )

                if self.attributeDictionary[key] == "None":
                    self.attributeDictionary[key] = ""

                if key == "history" and self.attributeDictionary[key] == "Default":
                    self.attributeDictionary[key] = (
                        f"created on {datetime.datetime.today().isoformat(' ')}"
                    )
                if self.attributeDictionary[key] == "Default" and (
                    key == "date_created" or key == "date_issued"
                ):
                    self.attributeDictionary[key] = datetime.datetime.today().isoformat(
                        " "
                    )

    def set_general_netcdf_attributes(self, iniItems, specificAttributeDictionary=None):

        # netCDF attributes from the configuration file or specificAttributeDictionary
        self.attributeDictionary = {}
        if specificAttributeDictionary is None:
            self.attributeDictionary["institution"] = iniItems.globalOptions[
                "institution"
            ]
            self.attributeDictionary["title"] = iniItems.globalOptions["title"]
            self.attributeDictionary["description"] = iniItems.globalOptions[
                "description"
            ]
        else:
            for ncAttributeKey, ncAttribute in specificAttributeDictionary.items():
                self.attributeDictionary[ncAttributeKey] = ncAttribute

    def createNetCDF(
        self,
        ncFileName,
        varName,
        varUnits,
        longName=None,
        standardName=None,
        static=False,
    ):

        rootgrp = nc.Dataset(ncFileName, "w", format=self.format)

        # time is unlimited, other dimensions are fixed
        if not static:
            rootgrp.createDimension("time", None)
        rootgrp.createDimension("lat", len(self.latitudes))
        rootgrp.createDimension("lon", len(self.longitudes))

        if not static:
            date_time = rootgrp.createVariable("time", "f4", ("time",))
            date_time.standard_name = "time"
            date_time.long_name = "Days since 1901-01-01"

            date_time.units = "days since 1901-01-01"

            date_time.calendar = "standard"

        lat = rootgrp.createVariable("lat", "f4", ("lat",))
        lat.long_name = "latitude"
        lat.units = "degrees_north"
        lat.standard_name = "latitude"

        lon = rootgrp.createVariable("lon", "f4", ("lon",))
        lon.standard_name = "longitude"
        lon.long_name = "longitude"
        lon.units = "degrees_east"

        lat[:] = self.latitudes
        lon[:] = self.longitudes

        shortVarName = varName
        longVarName = varName
        standardVarName = varName
        if longName is not None:
            longVarName = longName
        if standardName is not None:
            standardVarName = standardName

        var = rootgrp.createVariable(
            shortVarName,
            "f4",
            ("lat", "lon") if static else ("time", "lat", "lon"),
            fill_value=vos.MV,
            compression=self.compression,
            complevel=self.complevel,
        )
        var.standard_name = standardVarName
        var.long_name = longVarName
        var.units = varUnits

        attributeDictionary = self.attributeDictionary
        for k, v in attributeDictionary.items():
            setattr(rootgrp, k, v)

        rootgrp.sync()
        rootgrp.close()

    def data2NetCDF(self, ncFileName, shortVarName, varField, timeStamp, posCnt=None):

        rootgrp = _open_files.get(ncFileName)
        if rootgrp is None:
            rootgrp = nc.Dataset(ncFileName, "a")
            if rootgrp.data_model.startswith("NETCDF4"):
                # the default cache holds up to 64 MB per open variable; it is not needed
                # because every write covers whole chunks
                rootgrp.variables[shortVarName].set_var_chunk_cache(0, 1, 0.75)
            _open_files[ncFileName] = rootgrp

        # flip variable if necessary (to follow the CF convention)
        if self.netcdf_y_orientation_follow_cf_convention:
            varField = np.flipud(varField)

        if timeStamp is None:
            rootgrp.variables[shortVarName][:, :] = varField
        else:
            date_time = rootgrp.variables["time"]
            if posCnt is None:
                posCnt = len(date_time)
            date_time[posCnt] = nc.date2num(
                timeStamp, date_time.units, date_time.calendar
            )
            rootgrp.variables[shortVarName][posCnt, :, :] = varField

        rootgrp.sync()
