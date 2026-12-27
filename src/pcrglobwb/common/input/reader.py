import logging
import os

import numpy as np
import pcraster as pcr
import xarray as xr
from osgeo import gdal

from pcrglobwb.common import virtualOS as vos
from pcrglobwb.common.input.dataset import InputFile, input_type
from pcrglobwb.common.input.regrid import CloneGrid
from pcrglobwb.common.input.time_index import time_index

gdal.UseExceptions()

logger = logging.getLogger(__name__)


class InputReader:
    """Reads model inputs onto the clone grid.

    Creating the reader sets the PCRaster clone for the whole process. The clone must not
    change afterwards: its attributes are read once.
    """

    def __init__(self, inputDir, cloneMap):
        self.inputDir = inputDir
        self._files = {}
        # (geotransform, columns, rows, regridding method) of a PCRaster map: regridder
        self._map_regridders = {}

        cloneMap = self._full_path(cloneMap)
        pcr.setclone(cloneMap)
        logger.info(f"clone set from {cloneMap}")
        self.clone = CloneGrid()

    def read(
        self,
        source,
        varName="automatic",
        dateInput=None,
        time_index_method=None,
        valuescale=None,
        cover=None,
        specificFillValue=None,
        method="nearest",
        map_suffix=None,
    ):
        logger.debug(f"read file/value: {source}")

        if valuescale not in (None, "ldd", "nominal"):
            raise ValueError(f"{source}: unknown valuescale '{valuescale}'")
        if method == "bilinear" and valuescale is not None:
            raise ValueError(
                f"{source}: bilinear regridding is invalid for LDD and nominal maps"
            )
        kind = input_type(source, map_suffix)
        if (
            kind not in ("none", "netcdf", "zarr")
            and map_suffix is None
            and (varName != "automatic" or dateInput is not None)
        ):
            raise ValueError(
                f"{source} is not a netCDF file or zarr store, but variable {varName} "
                f"and date {dateInput} were requested"
            )

        if kind == "none":
            if cover is None:
                return None
            PCRmap = pcr.spatial(pcr.scalar(cover))

        elif kind == "number":
            PCRmap = pcr.spatial(pcr.scalar(float(source)))

        elif kind in ("netcdf", "zarr"):
            PCRmap = self._read_variable(
                self._full_path(source),
                varName,
                dateInput,
                time_index_method,
                specificFillValue,
                method,
            )

        else:
            PCRmap = self._read_pcrmap(
                self._full_path(f"{source}{map_suffix or ''}"), method
            )

        if valuescale == "ldd":
            codes = pcr.scalar(PCRmap)
            PCRmap = pcr.ldd(pcr.ifthen((codes > 0.0) & (codes < 10.0), PCRmap))
        elif valuescale == "nominal":
            PCRmap = pcr.nominal(pcr.ifthen(pcr.scalar(PCRmap) > 0.0, PCRmap))

        if cover is not None:
            PCRmap = pcr.cover(PCRmap, cover)

        return PCRmap

    def lookup(self, table, keys):
        # the value that the .tbl file gives for the key of each cell
        return pcr.lookupscalar(self._full_path(table), keys)

    def read_upstream_discharge(self, ncFile, dateInput):
        ncFile = self._full_path(ncFile)
        logger.debug(f"Reading Upstream Discharge: {ncFile}")
        ds = xr.open_dataset(ncFile, chunks="auto", engine="netcdf4")
        discharge = ds["discharge"].sel(time=dateInput).compute()
        # the file is on the clone grid but may cover only part of it, or none
        discharge = discharge.reindex(
            lat=self.clone.lat,
            lon=self.clone.lon,
            method="nearest",
            tolerance=0.1 * self.clone.cellsize,
        ).fillna(0.0)
        # numpy2pcr ignores strides
        values = np.ascontiguousarray(discharge.values)
        outPCR = pcr.numpy2pcr(pcr.Scalar, values, 0.0)
        ds.close()
        return outPCR

    # TODO: variable names should be handled by configuration/ini, then this can go
    def has_variable(self, ncFile, varName):
        # also true when the file has the variable under its alternative name
        f = self._open(self._full_path(ncFile))
        return f.variable_name(varName) in f.variables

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
        return f

    def _read_variable(
        self, path, varName, dateInput, time_index_method, specificFillValue, method
    ):
        f = self._open(path)
        varName = f.variable_name(varName)
        logger.debug(f"reading variable: {varName} from the file: {path}")

        var = f.variables[varName]
        dims = f.dims[varName]
        index = {"time": None, "level": 0, "lat": None, "lon": None}
        if set(dims) - set(index):
            raise ValueError(
                f"{path} (variable: {varName}) has dimensions {dims}; "
                f"only {list(index)} are supported"
            )

        if "time" in dims:
            index["time"] = time_index(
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

        selected = (index["time"], specificFillValue, method)
        last_selected, PCRmap = f.last_read.get(varName, (None, None))
        if selected == last_selected and PCRmap is not None:
            return PCRmap

        regridder = f.regridders.get(method)
        if regridder is None:
            regridder = f.regridders[method] = self.clone.regridder(
                f.variables["lat"][:], f.variables["lon"][:], method, path
            )
        index["lat"] = regridder.row_slice
        index["lon"] = regridder.col_slice
        values = var[tuple(index[dim] for dim in dims)]
        if dims.index("lon") < dims.index("lat"):
            # numpy2pcr ignores strides, so it would misread a transposed view
            values = np.ascontiguousarray(values.T)

        fill_value = specificFillValue
        if fill_value is None:
            fill_value = f.fill_value(varName)
        PCRmap = regridder.to_clone(values, float(fill_value))
        # keep the map only once it is asked for again, so that daily inputs hold no memory
        f.last_read[varName] = (
            selected,
            PCRmap if selected == last_selected else None,
        )
        return PCRmap

    def _read_pcrmap(self, mapFile, method):
        dataset = gdal.Open(mapFile)
        geotransform = dataset.GetGeoTransform()
        grid = (geotransform, dataset.RasterXSize, dataset.RasterYSize, method)
        regridder = self._map_regridders.get(grid)
        if regridder is None:
            xUL, cellsize, _, yUL, _, _ = geotransform
            lat = yUL - (np.arange(dataset.RasterYSize) + 0.5) * cellsize
            lon = xUL + (np.arange(dataset.RasterXSize) + 0.5) * cellsize
            regridder = self._map_regridders[grid] = self.clone.regridder(
                lat, lon, method, mapFile
            )
        row_slice, col_slice = regridder.row_slice, regridder.col_slice
        band = dataset.GetRasterBand(1)
        values = band.ReadAsArray(
            col_slice.start,
            row_slice.start,
            col_slice.stop - col_slice.start,
            row_slice.stop - row_slice.start,
        )
        valuescale = {
            "VS_BOOLEAN": pcr.Boolean,
            "VS_NOMINAL": pcr.Nominal,
            "VS_ORDINAL": pcr.Ordinal,
            "VS_SCALAR": pcr.Scalar,
            "VS_DIRECTION": pcr.Directional,
            "VS_LDD": pcr.Ldd,
        }[dataset.GetMetadataItem("PCRASTER_VALUESCALE")]
        return regridder.to_clone(values, band.GetNoDataValue(), valuescale)
