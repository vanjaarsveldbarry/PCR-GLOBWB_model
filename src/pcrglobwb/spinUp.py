import glob
import logging
import math
import os
import shutil

import pcraster as pcr

from pcrglobwb.common import basic_functions as bf

logger = logging.getLogger(__name__)


class SpinUp:

    def __init__(self, iniItems):

        self.noSpinUps = None

        # number of soil layers (excluding groundwater)
        self.numberOfLayers = int(
            iniItems.landSurfaceOptions["numberOfUpperSoilLayers"]
        )

        # option to save the netCDF files of the latest spin-up cycle
        self.spinUpOutputDir = None
        if "spinUpOutputDir" in iniItems.globalOptions:
            self.outNCDir = str(iniItems.outNCDir)
            if iniItems.globalOptions["spinUpOutputDir"] not in ["None", "False"]:
                self.spinUpOutputDir = bf.getFullPath(
                    iniItems.globalOptions["spinUpOutputDir"], self.outNCDir
                )
            if iniItems.globalOptions["spinUpOutputDir"] == "True":
                self.spinUpOutputDir = f"{self.outNCDir}/spin-up/"

        self.setupConvergence(iniItems)

    def setupConvergence(self, iniItems):

        self.noSpinUps = int(iniItems.globalOptions["maxSpinUpsInYears"])

        self.minConvForTotlSto = float(iniItems.globalOptions["minConvForTotlSto"])
        self.minConvForSoilSto = float(iniItems.globalOptions["minConvForSoilSto"])
        self.minConvForGwatSto = float(iniItems.globalOptions["minConvForGwatSto"])
        self.minConvForChanSto = float(iniItems.globalOptions["minConvForChanSto"])
        self.minConvForQualloc = float(
            iniItems.globalOptions.get("minConvForQualloc", self.minConvForTotlSto)
        )

        # a spin-up cycle ends on 31 December; one starting later would never update
        # QUAlloc's long-term states for the months before its start
        if (
            self.noSpinUps > 0
            and iniItems.waterManagementOptions.get("using_qualloc") == "True"
            and not str(iniItems.globalOptions["startTime"]).endswith("-01-01")
        ):
            raise ValueError(
                "spin-up with QUAlloc needs whole calendar years: startTime must be a 1 January"
            )

        # TODO: including the convergence of ResvSto (reservoir storage)

        # directory for end states (PCRaster maps)
        self.endStateDir = iniItems.endStateDir

    def soilStorageVolume(self, state, cellAreaMap):

        if self.numberOfLayers == 2:
            # (m3)
            return bf.getMapVolume(
                state["landSurface"]["topWaterLayer"]
                + state["landSurface"]["storUpp"]
                + +state["landSurface"]["storLow"]
                + state["groundwater"]["storGroundwater"],
                cellAreaMap,
            )

        if self.numberOfLayers == 3:
            # (m3)
            return bf.getMapVolume(
                state["landSurface"]["topWaterLayer"]
                + state["landSurface"]["storUpp000005"]
                + state["landSurface"]["storUpp005030"]
                + state["landSurface"]["storLow030150"]
                + state["groundwater"]["storGroundwater"],
                cellAreaMap,
            )

    def groundwaterStorageVolume(self, state, cellAreaMap):
        # (m3)
        return bf.getMapVolume(state["groundwater"]["storGroundwater"], cellAreaMap)

    def channelStorageVolume(self, state, cellAreaMap):
        # (m3)
        return bf.getMapVolume(state["routing"]["channelStorage"], cellAreaMap)

    def totalStorageVolume(self, state, cellAreaMap):
        # (m3)
        return (
            self.soilStorageVolume(state, cellAreaMap)
            + self.groundwaterStorageVolume(state, cellAreaMap)
            + bf.getMapVolume(
                state["landSurface"]["interceptStor"]
                + state["landSurface"]["snowFreeWater"]
                + state["landSurface"]["snowCoverSWE"],
                cellAreaMap,
            )
        )

    def quallocStateTotals(self, model):
        """One float per QUAlloc state: the map total, summed over the months.

        Floats and not fields: QUAlloc updates its state dictionaries in place.
        """
        if not model.landSurface.using_qualloc:
            return {}

        qualloc = model.landSurface.qualloc_model
        totals = {}
        for module, states in qualloc.initial_conditions.items():
            # constant zero when water quality is not evaluated
            if (
                module == "water_quality"
                and not qualloc.model_flags["water_quality_flag"]
            ):
                continue
            for name, value in states.items():
                fields = value.values() if isinstance(value, dict) else [value]
                totals[name] = 0.0
                for field in fields:
                    # not valid: the field is missing everywhere
                    total, valid = pcr.cellvalue(pcr.maptotal(field), 1)
                    if valid:
                        totals[name] += total
        return totals

    def quallocConvergence(self, beginTotals, endTotals):
        # units differ per state, so each is compared with itself only. The change is
        # relative to the larger of begin and end: the shipped initial states are zero,
        # and a state that is zero at both ends is left out.
        convQualloc, worst = 0.0, None
        for name, begin in beginTotals.items():
            end = endTotals[name]
            scale = max(abs(begin), abs(end))
            if scale == 0.0:
                continue
            conv = 100 * abs(end - begin) / scale
            if conv >= convQualloc:
                convQualloc, worst = conv, name

        logger.info(f"Delta QUAlloc states = {convQualloc:.2f} percent (max, {worst})")
        return convQualloc

    def checkConvergence(
        self,
        beginState,
        endState,
        spinUpRun,
        cellAreaMap,
        quallocBegin=None,
        quallocEnd=None,
    ):

        beginSoilSto = max(1e-20, self.soilStorageVolume(beginState, cellAreaMap))
        endSoilSto = self.soilStorageVolume(endState, cellAreaMap)

        convSoilSto = math.fabs(100 * (endSoilSto - beginSoilSto) / beginSoilSto)

        logger.info(
            f"Delta SoilStorage = {convSoilSto:.2f} percent ; SpinUp No. {spinUpRun} of {self.noSpinUps}"
        )

        beginGwatSto = max(
            1e-20, self.groundwaterStorageVolume(beginState, cellAreaMap)
        )
        endGwatSto = self.groundwaterStorageVolume(endState, cellAreaMap)

        convGwatSto = math.fabs(100 * (endGwatSto - beginGwatSto) / beginGwatSto)

        logger.info(f"Delta GwatStorage = {convGwatSto:.2f} percent")

        beginChanSto = max(1e-20, self.channelStorageVolume(beginState, cellAreaMap))
        endChanSto = self.channelStorageVolume(endState, cellAreaMap)

        convChanSto = math.fabs(100 * (endChanSto - beginChanSto) / beginChanSto)

        logger.info(f"Delta ChanStorage = {convChanSto:.2f} percent")

        beginTotlSto = max(1e-20, self.totalStorageVolume(beginState, cellAreaMap))
        endTotlSto = self.totalStorageVolume(endState, cellAreaMap)

        convTotlSto = math.fabs(100 * (endTotlSto - beginTotlSto) / beginTotlSto)

        logger.info(f"Delta TotlStorage = {convTotlSto:.2f} percent")

        convQualloc = 0.0
        if quallocBegin:
            convQualloc = self.quallocConvergence(quallocBegin, quallocEnd)

        if self.spinUpOutputDir is not None:
            logger.info(f"Moving spin-up netcdf files to {self.spinUpOutputDir}")

            # clean up the spin-up directory
            if os.path.exists(self.spinUpOutputDir):
                shutil.rmtree(self.spinUpOutputDir)
            os.makedirs(self.spinUpOutputDir)

            for filename in glob.glob(os.path.join(self.outNCDir, "*.nc")):
                shutil.move(filename, self.spinUpOutputDir)

        return (
            convSoilSto <= self.minConvForSoilSto
            and convGwatSto <= self.minConvForGwatSto
            and convChanSto <= self.minConvForChanSto
            and convTotlSto <= self.minConvForTotlSto
            and convQualloc <= self.minConvForQualloc
        )
