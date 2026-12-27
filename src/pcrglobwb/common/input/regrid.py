import functools
import os

import numpy as np
import pcraster as pcr
import pyinterp


class CloneGrid:
    """Geometry of the PCRaster clone, which must be set before and not change afterwards."""

    def __init__(self):
        clone = pcr.clone()
        self.cellsize = round(clone.cellSize() * 360000.0) / 360000.0
        self.rows = clone.nrRows()
        self.cols = clone.nrCols()
        self.lon = pcr.pcr2numpy(pcr.xcoordinate(pcr.boolean(1.0)), np.nan)[0, :]
        self.lat = pcr.pcr2numpy(pcr.ycoordinate(pcr.boolean(1.0)), np.nan)[:, 0]
        # (first, last and number of lat, the same of lon, regridding method): regridder
        self._regridders = {}

    @functools.cached_property
    def cell_centres(self):
        # (lon, lat) of every cell, flattened row by row
        lon, lat = np.meshgrid(self.lon, self.lat)
        return lon.ravel(), lat.ravel()

    def regridder(self, lat, lon, method, source):
        """Regridder to the clone from the grid with cell centres lat (descending) and lon.

        Only for square cells that are not finer than those of the clone.
        """
        lat, lon = np.ma.getdata(lat), np.ma.getdata(lon)
        grid = (
            float(lat[0]),
            float(lat[-1]),
            len(lat),
            float(lon[0]),
            float(lon[-1]),
            len(lon),
            method,
        )
        regridder = self._regridders.get(grid)
        if regridder is None:
            regridder = self._regridders[grid] = self._regridder(
                lat, lon, method, source
            )
        return regridder

    def _regridder(self, lat, lon, method, source):
        if lat[0] < lat[-1]:
            raise ValueError(f"{source}: latitudes must be descending")
        cellsize = float(lon[-1] - lon[0]) / (len(lon) - 1)
        # 1% margin for coordinates stored as float32
        if cellsize < 0.99 * self.cellsize:
            raise ValueError(
                f"{source}: input cell size {cellsize} is finer than the clone cell size "
                f"{self.cellsize}; aggregating to the clone is not supported"
            )
        row_index, row_inside, col_index, col_inside = self._input_cells(
            lat, lon, cellsize
        )
        if not (row_inside.any() and col_inside.any()):
            raise ValueError(f"{source}: input does not overlap the clone")

        # bilinear interpolation also needs the cells around the clone
        pad = 1 if method == "bilinear" else 0
        row_slice = slice(
            max(int(row_index[0]) - pad, 0),
            min(int(row_index[-1]) + 1 + pad, len(lat)),
        )
        col_slice = slice(
            max(int(col_index[0]) - pad, 0),
            min(int(col_index[-1]) + 1 + pad, len(lon)),
        )
        if method == "bilinear":
            return Bilinear(self, row_slice, col_slice, lat[row_slice], lon[col_slice])
        if method == "nearest":
            return Nearest(
                row_slice,
                col_slice,
                row_index - row_slice.start,
                row_inside,
                col_index - col_slice.start,
                col_inside,
            )
        raise ValueError(f"unknown regridding method: {method}")

    def _input_cells(self, lat, lon, cellsize):
        # for the clone rows, then the clone columns: the input cell of each and whether it lies in that cell
        # a clone centre on the edge between two cells takes the right or lower one, as GDAL does
        nudge = 0.01 * min(cellsize, self.cellsize)
        # the margin absorbs coordinates stored as float32
        max_distance = 0.5 * cellsize + 0.25 * self.cellsize
        cells = []
        # searchsorted needs ascending centres, so latitudes are negated
        for centres, targets in ((-lat, -self.lat), (lon, self.lon)):
            centres = np.asarray(centres, dtype=np.float64)
            targets = np.asarray(targets, dtype=np.float64)
            index = np.searchsorted(0.5 * (centres[1:] + centres[:-1]), targets + nudge)
            cells += [index, np.abs(centres[index] - targets) < max_distance]
        return cells


class Nearest:
    """Gives each clone cell the value of the input cell it lies in.

    Clone cells outside the input become missing. to_clone() takes the values of the
    input rows row_slice and columns col_slice.
    """

    def __init__(
        self, row_slice, col_slice, row_index, row_inside, col_index, col_inside
    ):
        self.row_slice = row_slice
        self.col_slice = col_slice
        self.row_index = row_index
        self.col_index = col_index
        self.is_clone_grid = np.array_equal(
            row_index, np.arange(row_slice.stop - row_slice.start)
        ) and np.array_equal(col_index, np.arange(col_slice.stop - col_slice.start))
        self.covers_clone = bool(row_inside.all() and col_inside.all())
        self.rows_outside = ~row_inside
        self.cols_outside = ~col_inside

    def to_clone(self, values, fill_value, valuescale=pcr.Scalar):
        # masked cells keep their fill value, which numpy2pcr turns into missing values
        values = np.ma.getdata(values)
        if not self.is_clone_grid:
            values = values.take(self.col_index, axis=1).take(self.row_index, axis=0)
        if not self.covers_clone:
            # an integer type may not be able to hold the fill value
            values = values.astype(
                np.float64 if valuescale == pcr.Scalar else values.dtype
            )
            values[self.rows_outside, :] = fill_value
            values[:, self.cols_outside] = fill_value
        return pcr.numpy2pcr(valuescale, values, fill_value)


class Bilinear:
    """Interpolates between the input cell centres; the result is always scalar.

    Clone cells outside the input cell centres become missing. to_clone() takes the
    values of the input rows row_slice and columns col_slice.
    """

    def __init__(self, clone, row_slice, col_slice, lat, lon):
        self.row_slice = row_slice
        self.col_slice = col_slice
        self.clone = clone
        self.x_axis = pyinterp.Axis(np.asarray(lon, dtype=np.float64))
        self.y_axis = pyinterp.Axis(np.asarray(lat[::-1], dtype=np.float64))

    def to_clone(self, values, fill_value, valuescale=pcr.Scalar):
        if not np.issubdtype(values.dtype, np.floating):
            values = values.astype(np.float64)
        values = np.ma.filled(values, np.nan)
        values = np.where(values == fill_value, np.nan, values)
        clone_lon, clone_lat = self.clone.cell_centres
        result = pyinterp.bivariate(
            pyinterp.Grid2D(self.x_axis, self.y_axis, values[::-1].T),
            clone_lon,
            clone_lat,
            num_threads=int(os.environ.get("PCRASTER_NR_WORKER_THREADS", 1)),
        )
        result = result.reshape(self.clone.rows, self.clone.cols)
        return pcr.numpy2pcr(pcr.Scalar, result, fill_value)
