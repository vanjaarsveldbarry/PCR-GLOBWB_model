import logging

import pcraster as pcr

from pcrglobwb.common import virtualOS as vos

logger = logging.getLogger(__name__)


class DomesticWaterDemand:

    def __init__(self, iniItems, reader, landmask):

        self.reader = reader
        self.iniItems = iniItems

        self.landmask = landmask

        # file information for domestic water demand (m/day)
        self.domesticWaterDemandOption = False
        if iniItems.waterDemandOptions["includeDomesticWaterDemand"] == "True":
            self.domesticWaterDemandOption = True
            logger.info("Domestic water demand is included in the calculation.")
        else:
            logger.info("Domestic water demand is NOT included in the calculation.")

        if self.domesticWaterDemandOption:
            self.domesticWaterDemandFile = iniItems.waterDemandOptions[
                "domesticWaterDemandFile"
            ]

    def update(self, currTimeStep, read_file=True):

        # get gross and net demand and return flow fraction, by reading input files or calculating them
        if read_file:
            self.read_domestic_water_demand_from_files(currTimeStep)
        else:
            self.calculate_domestic_water_demand_for_date(currTimeStep)

    def read_domestic_water_demand_from_files(self, currTimeStep):

        if currTimeStep.timeStepPCR == 1 or currTimeStep.day == 1:
            if self.domesticWaterDemandOption:

                self.domesticGrossDemand = pcr.max(
                    0.0,
                    pcr.cover(
                        self.reader.read(
                            self.domesticWaterDemandFile,
                            varName="domesticGrossDemand",
                            dateInput=currTimeStep.fulldate,
                            time_index_method="monthly",
                            map_suffix=f"w{currTimeStep.year}.0{currTimeStep.month:02d}",
                        ),
                        0.0,
                    ),
                )
                self.domesticNettoDemand = pcr.max(
                    0.0,
                    pcr.cover(
                        self.reader.read(
                            self.domesticWaterDemandFile,
                            varName="domesticNettoDemand",
                            dateInput=currTimeStep.fulldate,
                            time_index_method="monthly",
                            map_suffix=f"n{currTimeStep.year}.0{currTimeStep.month:02d}",
                        ),
                        0.0,
                    ),
                )
            else:
                self.domesticGrossDemand = pcr.spatial(pcr.scalar(0.0))
                self.domesticNettoDemand = pcr.spatial(pcr.scalar(0.0))
                logger.debug("Domestic water demand is NOT included.")

            # gross and net domestic water demand (m/day)
            self.domesticGrossDemand = pcr.cover(self.domesticGrossDemand, 0.0)
            self.domesticNettoDemand = pcr.cover(self.domesticNettoDemand, 0.0)
            self.domesticNettoDemand = pcr.min(
                self.domesticGrossDemand, self.domesticNettoDemand
            )

            self.domesticReturnFlowFraction = pcr.max(
                0.0,
                1.0
                - vos.getValDivZero(self.domesticNettoDemand, self.domesticGrossDemand),
            )

    def calculate_domestic_water_demand_for_date(self, currTimeStep):
        # TODO: We may want to calculate domestic water demand on the fly (read_file = False)
        pass
