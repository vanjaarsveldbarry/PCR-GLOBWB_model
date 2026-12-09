import datetime
import logging
import os

import pcraster as pcr

from pcrglobwb import variable_list as varDicts
from pcrglobwb.common import basic_functions as bf
from pcrglobwb.common import virtualOS as vos
from pcrglobwb.ncConverter import PCR2netCDF

logger = logging.getLogger(__name__)


class Reporting:

    def __init__(self, configuration, model, modelTime):

        # model (e.g. PCR-GLOBWB) and model time object
        self._model = model
        self._modelTime = modelTime

        self.configuration = configuration

        self._derived = self._build_derived()
        self._cache = {}

        output_options = (
            "outDailyTotNC",
            "outWeekTotNC",
            "outWeekAvgNC",
            "outMonthTotNC",
            "outMonthAvgNC",
            "outMonthEndNC",
            "outMonthMaxNC",
            "outAnnuaTotNC",
            "outAnnuaAvgNC",
            "outAnnuaEndNC",
            "outAnnuaMaxNC",
            "outDailyTotUpsAvgNC",
        )
        for option in output_options:
            vars(self)[option] = self._output_vars(option)
        self.variables_for_report = {
            var for option in output_options for var in vars(self)[option]
        } - {"None"}
        self.qualloc_variables_for_report = self.variables_for_report & set(
            varDicts.qualloc_units
        )
        self.derived_variables_for_report = (
            self.variables_for_report - self.qualloc_variables_for_report
        )
        if self.qualloc_variables_for_report and not model.landSurface.using_qualloc:
            raise ValueError(
                "Requested QUAlloc output variables while using_qualloc is not True: "
                f"{', '.join(sorted(self.qualloc_variables_for_report))}"
            )
        unknown = sorted(self.derived_variables_for_report - self._derived.keys())
        if unknown:
            raise ValueError(
                "Requested output variables that are unknown or not simulated in this "
                f"configuration: {', '.join(unknown)}"
            )

        self.initiate_reporting()

        self.landmask_for_reporting = None
        if (
            "landmask_for_reporting" in configuration.reportingOptions
            and self.configuration.reportingOptions["landmask_for_reporting"] != "None"
        ):
            self.landmask_for_reporting = vos.readPCRmapClone(
                configuration.reportingOptions["landmask_for_reporting"],
                configuration.globalOptions["inputDir"],
            )

    def _output_vars(self, option):
        return list(
            set(self.configuration.reportingOptions.get(option, "None").split(","))
        )

    def _create_netcdf(self, path, *args):
        # a sub-run continues the netCDF files of the run before it, so it must not truncate them
        if self.is_sub_run and os.path.exists(path):
            logger.info(f"Appending to existing {path}")
            return
        self.netcdfObj.createNetCDF(path, *args)

    def initiate_reporting(self):

        self.is_sub_run = self.configuration.reportingOptions["is_sub_run"] == "True"

        # output directory for netCDF files
        self.outNCDir = str(self.configuration.outNCDir)

        # RvB (23 Feb 2017): specific attributes to allow for multiple netcdfAttributes
        if "netcdfAttributesOptions" in vars(self.configuration):
            logger.info(
                "Passing specific netcdf attributes to the output files created"
            )
            specificAttributeDictionary = self.configuration.netcdfAttributesOptions
        else:
            specificAttributeDictionary = None
        self.netcdfObj = PCR2netCDF(self.configuration, specificAttributeDictionary)

        # netCDF output: daily
        if self.outDailyTotNC[0] != "None":
            for var in self.outDailyTotNC:

                logger.info(f"Creating daily netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_dailyTot_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # weekly totals
        if self.outWeekTotNC[0] != "None":
            for var in self.outWeekTotNC:
                # accumulator
                vars(self)[f"{var}WeekTot"] = None

                logger.info(f"Creating weekly accumulation netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_weekly_total_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_weekTot_output.nc",
                    short_name,
                    unit,
                    long_name,
                )

        if self.outWeekAvgNC[0] != "None":
            for var in self.outWeekAvgNC:
                # accumulator
                vars(self)[f"{var}WeekTot"] = None

                vars(self)[f"{var}WeekAvg"] = None

                logger.info(f"Creating weekly average netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_weekAvg_output.nc",
                    short_name,
                    unit,
                    long_name,
                )

        # monthly totals
        if self.outMonthTotNC[0] != "None":
            for var in self.outMonthTotNC:
                # accumulator
                vars(self)[f"{var}MonthTot"] = None

                logger.info(f"Creating monthly accumulation netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_monthly_total_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_monthTot_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # monthly averages
        if self.outMonthAvgNC[0] != "None":
            for var in self.outMonthAvgNC:
                # accumulator
                vars(self)[f"{var}MonthTot"] = None

                vars(self)[f"{var}MonthAvg"] = None

                logger.info(f"Creating monthly average netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_monthAvg_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

            # end of month
        if self.outMonthEndNC[0] != "None":
            for var in self.outMonthEndNC:
                logger.info(f"Creating monthly end netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_monthEnd_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # monthly maximum
        if self.outMonthMaxNC[0] != "None":
            for var in self.outMonthMaxNC:
                logger.info(f"Creating monthly maximum netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_monthMax_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

            # yearly totals
        if self.outAnnuaTotNC[0] != "None":
            for var in self.outAnnuaTotNC:
                # accumulator
                vars(self)[f"{var}AnnuaTot"] = None

                logger.info(f"Creating annual accumulation netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_yearly_total_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_annuaTot_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # yearly averages
        if self.outAnnuaAvgNC[0] != "None":
            for var in self.outAnnuaAvgNC:
                vars(self)[f"{var}AnnuaAvg"] = None

                # accumulator
                vars(self)[f"{var}AnnuaTot"] = None

                logger.info(f"Creating annual average netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_annuaAvg_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # end of year
        if self.outAnnuaEndNC[0] != "None":
            for var in self.outAnnuaEndNC:
                logger.info(f"Creating annual end netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_annuaEnd_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # yearly maximum
        if self.outAnnuaMaxNC[0] != "None":
            for var in self.outAnnuaMaxNC:
                logger.info(f"Creating annual maximum netcdf for {var}")

                short_name = varDicts.netcdf_short_name[var]
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_annuaMax_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

        # daily upstream average (through the LDD)
        if self.outDailyTotUpsAvgNC[0] != "None":
            for var in self.outDailyTotUpsAvgNC:
                logger.info(f"Creating daily upstream average (LDD) netcdf for {var}")

                short_name = f"upstream_average_{varDicts.netcdf_short_name[var]}"
                unit = varDicts.netcdf_unit[var]
                long_name = varDicts.netcdf_long_name[var]
                if long_name is None:
                    long_name = short_name
                long_name = f"upstream_average_{long_name}"
                standard_name = short_name
                if var in varDicts.netcdf_standard_name:
                    standard_name = varDicts.netcdf_standard_name[var]

                self._create_netcdf(
                    f"{self.outNCDir}/{var}_dailyTotUpsAvg_output.nc",
                    short_name,
                    unit,
                    long_name,
                    standard_name,
                )

    def _get(self, name):
        if name not in self._cache:
            self._cache[name] = self._derived[name]()
        return self._cache[name]

    def post_processing(self):

        self._cache = {}
        for var in self.derived_variables_for_report:
            vars(self)[var] = self._get(var)
        self.qualloc_post_processing()

        if self.landmask_for_reporting is not None:
            for var in self.variables_for_report:
                vars(self)[var] = pcr.ifthen(
                    self.landmask_for_reporting, vars(self)[var]
                )

        # save model parameters that are constant over time
        if self._modelTime.timeStepPCR == 1:
            # recession coefficient (day-1)
            pcr.report(
                pcr.ifthen(
                    self._model.routing.landmask, self._model.groundwater.recessionCoeff
                ),
                f"{self.configuration.mapsDir}/globalalpha.map",
            )

    def qualloc_post_processing(self):
        if not self.qualloc_variables_for_report:
            return
        qualloc = self._model.landSurface.qualloc_model
        wm = qualloc.water_management
        wq = wm.water_quality
        fields = {
            name: getattr(wm, name)
            for name in (
                "total_net_demand",
                "total_gross_demand",
                "total_consumption",
                "total_return_flow",
                "total_withdrawal",
                "total_allocation",
                "groundwater_withdrawal_capacity",
                "surfacewater_withdrawal_capacity",
            )
        }

        for name in qualloc.forcing_variables:
            fields[f"{name}_forcing"] = getattr(qualloc, name)

        for source in wm.source_names:
            for constituent in wq.constituent_names:
                fields[f"{source}_{constituent}_forcing"] = getattr(
                    qualloc, f"{source}_{constituent}"
                )
            for kind in ("potential", "actual", "unused"):
                for renewability in ("renewable", "nonrenewable"):
                    fields[f"{kind}_withdrawal_{renewability}_{source}"] = getattr(
                        wm, f"{kind}_{renewability}_withdrawal"
                    )[source]

        allocation = {
            "withdrawal": "allocated_withdrawal_per_sector",
            "demand": "allocated_demand_per_sector",
            "consumption": "consumed_demand_per_sector",
            "return_flow": "return_flow_demand_per_sector",
        }
        for sector in wm.sector_names:
            fields[f"{sector}_gross_demand"] = wm.gross_demand[sector]
            fields[f"{sector}_net_demand"] = wm.net_demand[sector]
            for root, attr in allocation.items():
                prefix = f"{root}_{sector}_allocated_to"
                for withdrawal in wm.withdrawal_names:
                    for source in wm.source_names:
                        target = f"{withdrawal}_{source}"
                        fields[f"{prefix}_{target}"] = getattr(wm, attr)[target][sector]
                fields[f"{prefix}_desalinated_water"] = getattr(
                    wm, f"{attr}_desalwater"
                )[sector]

        # monthly states are {first of month: field}; report the current month's
        for name, value in {
            **wm.get_final_conditions(),
            **wq.get_final_conditions(),
        }.items():
            if isinstance(value, dict):
                fields[name] = next(
                    f for d, f in value.items() if d.month == self._modelTime.month
                )

        missing = self.qualloc_variables_for_report - fields.keys()
        if missing:
            raise ValueError(
                "QUAlloc output variables not computed in this configuration: "
                f"{', '.join(sorted(missing))}"
            )
        for var in self.qualloc_variables_for_report:
            vars(self)[var] = pcr.scalar(fields[var])

    def _build_derived(self):
        meteo = self._model.meteo
        land_surface = self._model.landSurface
        groundwater = self._model.groundwater
        routing = self._model.routing
        get = self._get

        def land(field):
            return pcr.ifthen(routing.landmask, field)

        def per_area(field):
            return field / routing.cellArea

        def ratio(numerator, denominator):
            return bf.getValDivZero(numerator, denominator, bf.smallNumber)

        def accumulated(name):
            # m/day over the cell area, accumulated along the drainage network, in m3/s
            return lambda: (
                pcr.catchmenttotal(get(name) * routing.cellArea, routing.lddMap)
                / bf.secondsPerDay()
            )

        d = {
            # forcing
            "precipitation": lambda: land(meteo.precipitation),
            "temperature": lambda: land(meteo.temperature),
            "referencePotET": lambda: land(meteo.referencePotET),
            # potential and actual evaporation from the land surface (m)
            "totalLandSurfacePotET": lambda: land_surface.totalPotET,
            "totLandSurfaceActuaET": lambda: land_surface.actualET,
            "fractionLandSurfaceET": lambda: ratio(
                get("totLandSurfaceActuaET"), get("totalLandSurfacePotET")
            ),
            "interceptStor": lambda: land_surface.interceptStor,
            "snowCoverSWE": lambda: land_surface.snowCoverSWE,
            "snowFreeWater": lambda: land_surface.snowFreeWater,
            "incomingVolSnow": lambda: land_surface.incomingVolSnow,
            "transportVolSnow": lambda: land_surface.transportVolSnow,
            "incomingFreeWater": lambda: land_surface.incomingFreeWater,
            "transportFreeWater": lambda: land_surface.transportFreeWater,
            "topWaterLayer": lambda: land_surface.topWaterLayer,
            "storUppTotal": lambda: land_surface.storUppTotal,
            "storLowTotal": lambda: land_surface.storLowTotal,
            "interceptEvap": lambda: land_surface.interceptEvap,
            "actSnowFreeWaterEvap": lambda: land_surface.actSnowFreeWaterEvap,
            "topWaterLayerEvap": lambda: land_surface.openWaterEvap,
            "actBareSoilEvap": lambda: land_surface.actBareSoilEvap,
            "actTranspiTotal": lambda: land_surface.actTranspiTotal,
            "actTranspiUppTotal": lambda: land_surface.actTranspiUppTotal,
            "actTranspiLowTotal": lambda: land_surface.actTranspiLowTotal,
            "directRunoff": lambda: land_surface.directRunoff,
            "interflowTotal": lambda: land_surface.interflowTotal,
            "infiltration": lambda: land_surface.infiltration,
            "gwRecharge": lambda: land_surface.gwRecharge,
            "gwNetCapRise": lambda: pcr.ifthenelse(
                land_surface.gwRecharge < 0.0, get("gwRecharge") * (-1.0), 0.0
            ),
            # water demand (m)
            "irrGrossDemand": lambda: land_surface.irrGrossDemand,
            "nonIrrGrossDemand": lambda: land_surface.nonIrrGrossDemand,
            "totalGrossDemand": lambda: land_surface.totalPotentialGrossDemand,
            "satDegUpp": lambda: land_surface.satDegUppTotal,
            "satDegLow": lambda: land_surface.satDegLowTotal,
            "satDegTotal": lambda: land_surface.satDegTotal,
            "storGroundwater": lambda: groundwater.storGroundwater,
            "baseflow": lambda: groundwater.baseflow,
            # abstraction (m)
            "desalinationAbstraction": lambda: land_surface.desalinationAbstraction,
            "surfaceWaterAbstraction": lambda: land_surface.actSurfaceWaterAbstract,
            "nonFossilGroundwaterAbstraction": lambda: groundwater.nonFossilGroundwaterAbs,
            "fossilGroundwaterAbstraction": lambda: groundwater.fossilGroundwaterAbstr,
            "totalAbstraction": lambda: (
                get("desalinationAbstraction")
                + get("surfaceWaterAbstraction")
                + get("nonFossilGroundwaterAbstraction")
                + get("fossilGroundwaterAbstraction")
            ),
            # total evaporation from land and water fractions (m)
            "totalEvaporation": lambda: (
                land_surface.actualET + routing.waterBodyEvaporation
            ),
            "fractionTotalEvaporation": lambda: ratio(
                get("totalEvaporation"),
                land_surface.totalPotET + routing.waterBodyPotEvap,
            ),
            "totalPotentialEvaporation": lambda: (
                land_surface.totalPotET + routing.waterBodyPotEvap
            ),
            # runoff from the land surface, excluding local changes in water bodies (m)
            "runoff": lambda: routing.runoff,
            # discharge (m3/s)
            "discharge": lambda: routing.disChanWaterBody,
        }

        if land_surface.numberOfSoilLayers == 3:
            # soil moisture of (approximately) the upper 5 cm of soil: (m) and (%)
            d["storUppSurface"] = lambda: land_surface.storUpp000005
            d["satDegUppSurface"] = lambda: land_surface.satDegUpp000005

        # fraction of surface water bodies
        d["dynamicFracWat"] = lambda: routing.dynamicFracWat

        if land_surface.numberOfSoilLayers == 3:
            d["storUpp000005"] = lambda: land_surface.storUpp000005
            d["storUpp005030"] = lambda: land_surface.storUpp005030
            d["storLow030150"] = lambda: land_surface.storLow030150

        d.update(
            {
                # water balance of the land surface (excluding surface water bodies)
                "land_surface_water_balance": lambda: self._model.waterBalance,
                "accuDirectRunoff": accumulated("directRunoff"),
                "accuInterflowTotal": accumulated("interflowTotal"),
                "accuBaseflow": accumulated("baseflow"),
                "accuRunoff": accumulated("runoff"),
                "accuSurfaceWaterAbstraction": accumulated("surfaceWaterAbstraction"),
                # local changes in water bodies (abstraction, return flow, evaporation, bed exchange),
                # excluding runoff
                "local_water_body_flux": lambda: (
                    per_area(routing.local_input_to_surface_water) - get("runoff")
                ),
                # total runoff from local land surface runoff and local changes in water bodies (m);
                # equals routing.local_input_to_surface_water / routing.cellArea
                "totalRunoff": lambda: get("runoff") + get("local_water_body_flux"),
                # water body evaporation from surface water fractions only (m)
                "waterBodyActEvaporation": lambda: routing.waterBodyEvaporation,
                "waterBodyPotEvaporation": lambda: routing.waterBodyPotEvap,
                "fractionWaterBodyEvaporation": lambda: ratio(
                    get("waterBodyActEvaporation"), get("waterBodyPotEvaporation")
                ),
                "accuWaterBodyActEvaporation": accumulated("waterBodyActEvaporation"),
                # land surface evaporation (m)
                "actualET": lambda: land_surface.actualET,
                "storGroundwaterFossil": lambda: groundwater.storGroundwaterFossil,
                # total (non-fossil and fossil) groundwater storage
                "storGroundwaterTotal": lambda: (
                    groundwater.storGroundwater + groundwater.storGroundwaterFossil
                ),
                # accumulated total groundwater storage along the drainage network (m3)
                "accuStorGroundwaterTotalVolume": lambda: pcr.catchmenttotal(
                    get("storGroundwaterTotal") * routing.cellArea, routing.lddMap
                ),
                # total active storage thickness of the water column (m): interception, snow, soil
                # and non-fossil groundwater (excluding fossil groundwater)
                "totalActiveStorageThickness": lambda: land(
                    per_area(routing.channelStorage)
                    + land_surface.totalSto
                    + groundwater.storGroundwater
                ),
                # total water storage thickness of the water column (m): interception, snow, soil,
                # and non-fossil and fossil groundwater; usually used for GRACE comparison
                "totalWaterStorageThickness": lambda: (
                    get("totalActiveStorageThickness")
                    + groundwater.storGroundwaterFossil
                ),
                # total water storage volume of the water column (m3)
                "totalWaterStorageVolume": lambda: (
                    get("totalWaterStorageThickness") * routing.cellArea
                ),
                # surface water storage (m); may be negative
                "surfaceWaterStorage": lambda: per_area(routing.channelStorage),
                # river/surface water level above the channel/surface water bottom
                "surfaceWaterLevel": lambda: pcr.max(
                    0.0,
                    land(
                        pcr.ifthenelse(
                            get("dynamicFracWat") > 0.0,
                            routing.channelStorage
                            / (get("dynamicFracWat") * routing.cellArea),
                            0.0,
                        )
                    ),
                ),
                # Menno: fractions of the water sources allocated to satisfy the water demand per cell
                "fracSurfaceWaterAllocation": lambda: pcr.ifthenelse(
                    get("totalGrossDemand") < bf.smallNumber,
                    1.0,
                    land(
                        ratio(
                            land_surface.allocSurfaceWaterAbstract,
                            get("totalGrossDemand"),
                        )
                    ),
                ),
                "fracNonFossilGroundwaterAllocation": lambda: land(
                    ratio(
                        groundwater.allocNonFossilGroundwater, get("totalGrossDemand")
                    )
                ),
                "fracOtherWaterSourceAllocation": lambda: land(
                    ratio(groundwater.unmetDemand, get("totalGrossDemand"))
                ),
                "fracDesalinatedWaterAllocation": lambda: land(
                    ratio(land_surface.desalinationAllocation, get("totalGrossDemand"))
                ),
                "totalFracWaterSourceAllocation": lambda: (
                    get("fracSurfaceWaterAllocation")
                    + get("fracNonFossilGroundwaterAllocation")
                    + get("fracOtherWaterSourceAllocation")
                    + get("fracDesalinatedWaterAllocation")
                ),
                # Stefanie: lake and reservoir storage (m3), after lake/reservoir outflow
                "waterBodyStorage": lambda: land(
                    pcr.cover(
                        pcr.ifthen(
                            pcr.scalar(routing.WaterBodies.waterBodyIds) > 0.0,
                            routing.WaterBodies.waterBodyStorage,
                        ),
                        0.0,
                    )
                ),
                # (m)
                "snowMelt": lambda: land_surface.snowMelt,
                # (m3)
                "channelStorage": lambda: land(pcr.cover(routing.channelStorage, 0.0)),
            }
        )

        # DynQual
        if routing.quality:
            d.update(
                {
                    # water temperature (K)
                    "waterTemp": lambda: routing.waterTemp,
                    # water height (m)
                    "waterHeight": lambda: routing.water_height,
                    # ice thickness (m)
                    "iceThickness": lambda: routing.iceThickness,
                    # power plant flows: minimum demands of temperature-dependent technologies (m3/s)
                    "powerplants_fw_qmin": lambda: land(
                        land_surface.water_demand.water_demand_thermoelectric.powerplants_fw_qmin
                    ),
                    # water temperature dependent demands of temperature-dependent technologies (m3/s)
                    "powerplants_fw_q": lambda: land(
                        land_surface.water_demand.water_demand_thermoelectric.powerplants_fw_q
                    ),
                    # unrouted temperature loadings from power plants (W), temperature-dependent
                    # technologies
                    "PowTwload": lambda: land(routing.PowTwload),
                    # salinity pollution: load (g), routed (g), concentration (mg/L), flux (g/s)
                    "TDSload": lambda: routing.TDSload,
                    "routedTDS": lambda: routing.routedTDS,
                    "salinity": lambda: routing.salinity,
                    "TDSflux": lambda: pcr.ifthen(
                        routing.salinity != vos.MV,
                        get("salinity") * routing.disChanWaterBody,
                    ),
                    # organic pollution: load (g), routed (g), concentration (mg/L), flux (g/s)
                    "BODload": lambda: routing.BODload,
                    "routedBOD": lambda: routing.routedBOD,
                    "organic": lambda: routing.organic,
                    "BODflux": lambda: pcr.ifthen(
                        routing.organic != vos.MV,
                        get("organic") * routing.disChanWaterBody,
                    ),
                    # dissolved oxygen (mg/L)
                    "dissolved_oxygen": lambda: routing.dissolved_oxygen,
                    # pathogen pollution: load (million cfu), routed (million cfu),
                    # concentration (cfu/100mL), flux (million cfu/s)
                    "FCload": lambda: routing.FCload,
                    "routedFC": lambda: routing.routedFC,
                    "pathogen": lambda: routing.pathogen,
                    "FCflux": lambda: pcr.ifthen(
                        routing.pathogen != vos.MV,
                        get("pathogen") * routing.disChanWaterBody * 0.01,
                    ),
                }
            )

            if routing.loadsPerSector:
                for name in (
                    "Dom_TDSload",
                    "Man_TDSload",
                    "USR_TDSload",
                    "Irr_TDSload",
                    "routedDomTDS",
                    "routedManTDS",
                    "routedUSRTDS",
                    "routedIrrTDS",
                    "Dom_BODload",
                    "Man_BODload",
                    "USR_BODload",
                    "intLiv_BODload",
                    "extLiv_BODload",
                    "routedDomBOD",
                    "routedManBOD",
                    "routedUSRBOD",
                    "routedintLivBOD",
                    "routedextLivBOD",
                    "Dom_FCload",
                    "Man_FCload",
                    "USR_FCload",
                    "intLiv_FCload",
                    "extLiv_FCload",
                    "routedDomFC",
                    "routedManFC",
                    "routedUSRFC",
                    "routedintLivFC",
                    "routedextLivFC",
                ):
                    d[name] = lambda name=name: getattr(routing, name)

        # reporting variables of irrigated land cover types (m/day, averaged over the cell area)
        if land_surface.includeIrrigation:

            def irrigated(field_of):
                def total():
                    paddy = land_surface.landCoverObj["irrPaddy"]
                    non_paddy = land_surface.landCoverObj["irrNonPaddy"]
                    return (
                        field_of(paddy) * paddy.fracVegCover
                        + field_of(non_paddy) * non_paddy.fracVegCover
                    )

                return total

            d["precipitation_at_irrigation"] = irrigated(lambda lc: meteo.precipitation)
            d["netLqWaterToSoil_at_irrigation"] = irrigated(
                lambda lc: lc.netLqWaterToSoil
            )
            d["evaporation_from_irrigation"] = irrigated(lambda lc: lc.actualET)
            d["transpiration_from_irrigation"] = irrigated(
                lambda lc: lc.actTranspiTotal
            )
        else:
            for name in (
                "precipitation_at_irrigation",
                "netLqWaterToSoil_at_irrigation",
                "evaporation_from_irrigation",
                "transpiration_from_irrigation",
            ):
                d[name] = lambda: land(pcr.spatial(pcr.scalar(0.0)))

        d.update(
            {
                # total groundwater abstraction (m), assuming otherWaterSourceAbstraction is fossil
                # groundwater abstraction
                "totalGroundwaterAbstraction": lambda: (
                    get("nonFossilGroundwaterAbstraction")
                    + get("fossilGroundwaterAbstraction")
                ),
                # net liquid water passing to the soil
                "net_liquid_water_to_soil": lambda: land_surface.netLqWaterToSoil,
                # consumptive water use and return flow of the non-irrigation water demand (m/day)
                "nonIrrWaterConsumption": lambda: land_surface.nonIrrWaterConsumption,
                "nonIrrReturnFlow": lambda: land_surface.nonIrrReturnFlow,
                "accuNonIrrReturnFlow": accumulated("nonIrrReturnFlow"),
                # return flow due to groundwater abstraction (m/day); before 24 May 2015 it was not
                # divided by routing.cellArea; zero if there is no groundwater abstraction
                "groundwaterAbsReturnFlow": lambda: per_area(routing.riverbedExchange),
                # surface water infiltration to groundwater (m/day); a better name than
                # groundwaterAbsReturnFlow
                "surfaceWaterInf": lambda: per_area(routing.riverbedExchange),
                "accuSurfaceWaterInf": accumulated("surfaceWaterInf"),
                # net groundwater discharge (m/day)
                "netGroundwaterDischarge": lambda: (
                    get("baseflow") - get("surfaceWaterInf")
                ),
                "accuNetGroundwaterDischarge": accumulated("netGroundwaterDischarge"),
                # water withdrawal of the irrigation sector (m/day)
                "irrigationWaterWithdrawal": lambda: land(
                    per_area(land_surface.irrigationWaterWithdrawal)
                ),
            }
        )

        # gross demand, withdrawal and return flow per non-irrigation sector (m/day)
        sectors = ("domestic", "industry", "livestock", "manufacture", "thermoelectric")
        for sector in sectors:
            d[f"{sector}GrossDemand"] = lambda sector=sector: land(
                getattr(
                    getattr(land_surface.water_demand, f"water_demand_{sector}"),
                    f"{sector}GrossDemand",
                )
            )
        for sector in sectors:
            d[f"{sector}WaterWithdrawal"] = lambda sector=sector: land(
                per_area(getattr(land_surface, f"{sector}WaterWithdrawal"))
            )
        for sector in sectors:
            d[f"{sector}ReturnFlow"] = lambda sector=sector: land(
                per_area(land_surface.nonIrrReturnFlowVolumePerSector[sector])
            )

        # water withdrawal variables as volume (m3)
        for var in (
            "totalGroundwaterAbstraction",
            "surfaceWaterAbstraction",
            "desalinationAbstraction",
            "domesticWaterWithdrawal",
            "industryWaterWithdrawal",
            "livestockWaterWithdrawal",
            "irrigationWaterWithdrawal",
            "irrGrossDemand",
            "nonIrrGrossDemand",
            "totalGrossDemand",
        ):
            d[f"{var}Volume"] = lambda var=var: routing.cellArea * get(var)

        for var in (
            "precipitation_at_irrigation",
            "evaporation_from_irrigation",
            "netLqWaterToSoil_at_irrigation",
            "transpiration_from_irrigation",
        ):
            d[f"{var}_volume"] = lambda var=var: get(var) * routing.cellArea

        d.update(
            {
                # fluxes from water bodies (lakes and reservoirs) (m3/s)
                "lake_and_reservoir_inflow": lambda: routing.WaterBodies.inflowInM3PerSec,
                # estimate of the total groundwater storage: thickness (m) and volume (m3); may be
                # negative
                "groundwaterThicknessEstimate": lambda: (
                    get("storGroundwater") + get("storGroundwaterFossil")
                ),
                "groundwaterVolumeEstimate": lambda: (
                    get("groundwaterThicknessEstimate") * routing.cellArea
                ),
                "accuGroundwaterVolumeEstimate": lambda: pcr.catchmenttotal(
                    get("groundwaterVolumeEstimate"), routing.lddMap
                ),
            }
        )

        return d

    def report(self):
        self.post_processing()

        # time stamp for reporting
        timeStamp = datetime.datetime(
            self._modelTime.year, self._modelTime.month, self._modelTime.day, 0
        )

        logger.info(f"reporting for time {self._modelTime.currTime}")

        # daily netCDF output
        if self.outDailyTotNC[0] != "None":
            for var in self.outDailyTotNC:

                short_name = varDicts.netcdf_short_name[var]

                self.netcdfObj.data2NetCDF(
                    f"{self.outNCDir}/{var}_dailyTot_output.nc",
                    short_name,
                    pcr.pcr2numpy(self.__getattribute__(var), vos.MV),
                    timeStamp,
                )

        # weekly totals; weeks end on day-of-year multiples of 7 and at the end of the year
        if self.outWeekTotNC[0] != "None":
            for var in self.outWeekTotNC:
                # initialize at the start of the simulation or reset at the start of the week
                if self._modelTime.timeStepPCR == 1 or self._modelTime.doy % 7 == 1:
                    vars(self)[f"{var}WeekTot"] = pcr.scalar(0.0)
                    vars(self)[f"{var}_ndays_week"] = pcr.scalar(0.0)

                valid = pcr.ifthen(
                    pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                )
                vars(self)[f"{var}WeekTot"] += pcr.ifthenelse(
                    valid, vars(self)[var], pcr.scalar(0.0)
                )
                vars(self)[f"{var}_ndays_week"] += pcr.ifthenelse(
                    valid, pcr.scalar(1.0), pcr.scalar(0.0)
                )

                # total and report (53 weeks per year)
                if self._modelTime.doy % 7 == 0 or self._modelTime.endYear:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_weekTot_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}WeekTot"), vos.MV),
                        timeStamp,
                    )

        # weekly averages
        if self.outWeekAvgNC[0] != "None":
            for var in self.outWeekAvgNC:

                # only if no accumulator is defined
                if var not in self.outWeekTotNC:

                    # initialize at the start of the simulation or reset at the start of the week
                    if self._modelTime.timeStepPCR == 1 or self._modelTime.doy % 7 == 1:
                        vars(self)[f"{var}WeekTot"] = pcr.scalar(0.0)
                        vars(self)[f"{var}_ndays_week"] = pcr.scalar(0.0)

                    valid = pcr.ifthen(
                        pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                    )
                    vars(self)[f"{var}WeekTot"] += pcr.ifthenelse(
                        valid, vars(self)[var], pcr.scalar(0.0)
                    )
                    vars(self)[f"{var}_ndays_week"] += pcr.ifthenelse(
                        valid, pcr.scalar(1.0), pcr.scalar(0.0)
                    )

                # average and report (53 weeks per year)
                if self._modelTime.doy % 7 == 0 or self._modelTime.endYear:

                    vars(self)[f"{var}WeekAvg"] = pcr.ifthenelse(
                        vars(self)[f"{var}_ndays_week"] > 0.0,
                        vars(self)[f"{var}WeekTot"] / vars(self)[f"{var}_ndays_week"],
                        pcr.scalar(vos.MV),
                    )

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_weekAvg_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}WeekAvg"), vos.MV),
                        timeStamp,
                    )

        # monthly netCDF output: totals
        if self.outMonthTotNC[0] != "None":
            for var in self.outMonthTotNC:

                # initialize at the start of the simulation or reset at the start of the month
                if self._modelTime.timeStepPCR == 1 or self._modelTime.day == 1:
                    vars(self)[f"{var}MonthTot"] = pcr.scalar(0.0)
                    vars(self)[f"{var}_ndays_month"] = pcr.scalar(0.0)

                valid = pcr.ifthen(
                    pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                )
                vars(self)[f"{var}MonthTot"] += pcr.ifthenelse(
                    valid, vars(self)[var], pcr.scalar(0.0)
                )
                vars(self)[f"{var}_ndays_month"] += pcr.ifthenelse(
                    valid, pcr.scalar(1.0), pcr.scalar(0.0)
                )

                if self._modelTime.endMonth:

                    short_name = varDicts.netcdf_short_name[var]

                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_monthTot_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}MonthTot"), vos.MV),
                        timeStamp,
                    )
        # averages
        if self.outMonthAvgNC[0] != "None":
            for var in self.outMonthAvgNC:

                # only if no accumulator is defined
                if var not in self.outMonthTotNC:

                    # initialize at the start of the simulation or reset at the start of the month
                    if self._modelTime.timeStepPCR == 1 or self._modelTime.day == 1:
                        vars(self)[f"{var}MonthTot"] = pcr.scalar(0.0)
                        vars(self)[f"{var}_ndays_month"] = pcr.scalar(0.0)

                    valid = pcr.ifthen(
                        pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                    )
                    vars(self)[f"{var}MonthTot"] += pcr.ifthenelse(
                        valid, vars(self)[var], pcr.scalar(0.0)
                    )
                    vars(self)[f"{var}_ndays_month"] += pcr.ifthenelse(
                        valid, pcr.scalar(1.0), pcr.scalar(0.0)
                    )

                if self._modelTime.endMonth:
                    vars(self)[f"{var}MonthAvg"] = pcr.ifthenelse(
                        vars(self)[f"{var}_ndays_month"] > 0.0,
                        vars(self)[f"{var}MonthTot"] / vars(self)[f"{var}_ndays_month"],
                        pcr.scalar(vos.MV),
                    )
                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_monthAvg_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}MonthAvg"), vos.MV),
                        timeStamp,
                    )

        # end of month
        if self.outMonthEndNC[0] != "None":
            for var in self.outMonthEndNC:

                if self._modelTime.endMonth:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_monthEnd_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(var), vos.MV),
                        timeStamp,
                    )

        # maximum
        if self.outMonthMaxNC[0] != "None":
            for var in self.outMonthMaxNC:

                # initialize at the start of the simulation or reset at the start of the month
                if self._modelTime.timeStepPCR == 1 or self._modelTime.day == 1:
                    vars(self)[f"{var}MonthMax"] = pcr.scalar(0.0)
                    vars(self)[f"{var}MonthMax"] = vars(self)[var]

                vars(self)[f"{var}MonthMax"] = pcr.max(
                    vars(self)[var], vars(self)[f"{var}MonthMax"]
                )

                if self._modelTime.endMonth:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_monthMax_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}MonthMax"), vos.MV),
                        timeStamp,
                    )

        # yearly netCDF output: totals
        if self.outAnnuaTotNC[0] != "None":
            for var in self.outAnnuaTotNC:

                # initialize at the start of the simulation or reset at the start of the year
                if self._modelTime.timeStepPCR == 1 or self._modelTime.doy == 1:
                    vars(self)[f"{var}AnnuaTot"] = pcr.scalar(0.0)
                    vars(self)[f"{var}_ndays_year"] = pcr.scalar(0.0)

                valid = pcr.ifthen(
                    pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                )
                vars(self)[f"{var}AnnuaTot"] += pcr.ifthenelse(
                    valid, vars(self)[var], pcr.scalar(0.0)
                )
                vars(self)[f"{var}_ndays_year"] += pcr.ifthenelse(
                    valid, pcr.scalar(1.0), pcr.scalar(0.0)
                )

                if self._modelTime.endYear:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_annuaTot_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}AnnuaTot"), vos.MV),
                        timeStamp,
                    )

        # averages
        if self.outAnnuaAvgNC[0] != "None":
            for var in self.outAnnuaAvgNC:

                # only if no accumulator is defined
                if var not in self.outAnnuaTotNC:

                    # initialize at the start of the simulation or reset at the start of the year
                    if self._modelTime.timeStepPCR == 1 or self._modelTime.doy == 1:
                        vars(self)[f"{var}AnnuaTot"] = pcr.scalar(0.0)
                        vars(self)[f"{var}_ndays_year"] = pcr.scalar(0.0)

                    valid = pcr.ifthen(
                        pcr.defined(vars(self)[var]), vars(self)[var] != vos.MV
                    )
                    vars(self)[f"{var}AnnuaTot"] += pcr.ifthenelse(
                        valid, vars(self)[var], pcr.scalar(0.0)
                    )
                    vars(self)[f"{var}_ndays_year"] += pcr.ifthenelse(
                        valid, pcr.scalar(1.0), pcr.scalar(0.0)
                    )

                if self._modelTime.endYear:

                    vars(self)[f"{var}AnnuaAvg"] = pcr.ifthenelse(
                        vars(self)[f"{var}_ndays_year"] > 0.0,
                        vars(self)[f"{var}AnnuaTot"] / vars(self)[f"{var}_ndays_year"],
                        pcr.scalar(vos.MV),
                    )

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_annuaAvg_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}AnnuaAvg"), vos.MV),
                        timeStamp,
                    )

        # end of year
        if self.outAnnuaEndNC[0] != "None":
            for var in self.outAnnuaEndNC:

                if self._modelTime.endYear:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_annuaEnd_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(var), vos.MV),
                        timeStamp,
                    )

        # maximum
        if self.outAnnuaMaxNC[0] != "None":
            for var in self.outAnnuaMaxNC:

                # initialize at the start of the simulation or reset at the start of the year
                if self._modelTime.timeStepPCR == 1 or self._modelTime.doy == 1:
                    vars(self)[f"{var}AnnuaMax"] = pcr.scalar(0.0)
                    vars(self)[f"{var}AnnuaMax"] = vars(self)[var]

                vars(self)[f"{var}AnnuaMax"] = pcr.max(
                    vars(self)[var], vars(self)[f"{var}AnnuaMax"]
                )

                if self._modelTime.endYear:

                    short_name = varDicts.netcdf_short_name[var]
                    self.netcdfObj.data2NetCDF(
                        f"{self.outNCDir}/{var}_annuaMax_output.nc",
                        short_name,
                        pcr.pcr2numpy(self.__getattribute__(f"{var}AnnuaMax"), vos.MV),
                        timeStamp,
                    )

        # daily upstream average (through the LDD)
        if self.outDailyTotUpsAvgNC[0] != "None":
            for var in self.outDailyTotUpsAvgNC:

                # upstream area
                if self._modelTime.timeStepPCR == 1:
                    self.upstream_area = pcr.catchmenttotal(
                        self._model.routing.cellArea, self._model.routing.lddMap
                    )

                # upstream average
                vars(self)[f"{var}DailyTotUpsAvg"] = (
                    pcr.catchmenttotal(
                        vars(self)[var] * self._model.routing.cellArea,
                        self._model.routing.lddMap,
                    )
                    / self.upstream_area
                )

                short_name = f"upstream_average_{varDicts.netcdf_short_name[var]}"

                self.netcdfObj.data2NetCDF(
                    f"{self.outNCDir}/{var}_dailyTotUpsAvg_output.nc",
                    short_name,
                    pcr.pcr2numpy(
                        self.__getattribute__(f"{var}DailyTotUpsAvg"), vos.MV
                    ),
                    timeStamp,
                )
