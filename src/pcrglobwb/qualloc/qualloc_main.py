import datetime
import logging
from copy import deepcopy

import pcraster as pcr

from pcrglobwb.common import virtualOS as vos
from pcrglobwb.qualloc.basic_functions import (
    pcr_return_val_div_zero,
    pcr_share_identical_maps,
    split_option,
)
from pcrglobwb.qualloc.water_management import (
    very_small_number,
    water_management,
)
from pcrglobwb.qualloc.water_quality import (
    unattainable_threshold,
    water_quality,
)

logger = logging.getLogger(__name__)


# lower-cased names of the water demand keyword arguments of update(); must match
# the keys of the forcing dictionary built there
demand_forcing_variables = (
    "irrigationgrossdemand",
    "domesticgrossdemand",
    "domesticnettodemand",
    "industrygrossdemand",
    "industrynettodemand",
    "livestockgrossdemand",
    "livestocknettodemand",
    "manufacturegrossdemand",
    "manufacturenettodemand",
    "thermoelectricgrossdemand",
    "thermoelectricnettodemand",
    "environmentgrossdemand",
)

constituent_names = ["temperature", "organic", "salinity", "pathogen"]
quality_states = [
    f"{source_name}_longterm_{constituent_name}"
    for source_name in ["groundwater", "surfacewater"]
    for constituent_name in constituent_names
]


def ncvariable_name(section, key):
    # the reader finds the variable itself unless the file has more than one
    return section.get(f"{key}_ncvariable", "automatic")


class qualloc_model:

    def __init__(
        self,
        iniItems,
        reader,
        model_time,
        initial_state=None,
    ):

        self.iniItems = iniItems
        self.reader = reader

        self.model_flags = {}

        self.model_flags["water_quality_flag"] = (
            self.iniItems.quallocOptions["water_quality_flag"] == "True"
        )
        if (
            self.model_flags["water_quality_flag"]
            and self.iniItems.waterQualityOptions["quality"] != "True"
        ):
            raise ValueError(
                "[quallocOptions] water_quality_flag = True requires "
                "[waterQualityOptions] quality = True"
            )

        self.model_flags["groundwater_pumping_capacity_flag"] = False
        if (
            "groundwater_regional_pumping_capacity" in self.iniItems.quallocOptions
            and self.iniItems.quallocOptions["groundwater_regional_pumping_capacity"]
            != "None"
        ):
            self.model_flags["groundwater_pumping_capacity_flag"] = True

        self.model_flags["surfacewater_pumping_capacity_flag"] = False
        if (
            "surfacewater_regional_pumping_capacity" in self.iniItems.quallocOptions
            and self.iniItems.quallocOptions["surfacewater_regional_pumping_capacity"]
            != "None"
        ):
            self.model_flags["surfacewater_pumping_capacity_flag"] = True

        self.model_flags["desalinated_water_use_flag"] = False
        if (
            "desalinated_water_use" in self.iniItems.quallocOptions
            and self.iniItems.quallocOptions["desalinated_water_use"] != "None"
        ):
            self.model_flags["desalinated_water_use_flag"] = True

        self.initial_state = initial_state

        self.model_time = model_time

        logger.info(
            str.join(
                "\n",
                (
                    "",
                    "",
                    "#" * 80,
                    f"# {'QUAlloc water use and allocation model':76} #",
                    "#" * 80,
                    "",
                    "",
                ),
            )
        )

        logger.info(
            f"QUAlloc run over {self.model_time.startTime} - {self.model_time.endTime} using daily time increments"
        )

    def initialize(self):

        # stand-alone QUAlloc: read the land mask
        self.landmask = pcr.boolean(
            self.reader.read(self.iniItems.globalOptions["cloneMap"])
        )

        self.cellarea = self.reader.read(
            self.iniItems.routingOptions["cellAreaMap"],
            ncvariable_name(self.iniItems.routingOptions, "cellAreaMap"),
        )

        # check the use of pumping capacity
        for source_name in ["groundwater", "surfacewater"]:
            ini_name = f"{source_name}_longterm_potential_withdrawal_ini"
            if not self.model_flags[f"{source_name}_pumping_capacity_flag"]:
                continue
            if self.iniItems.quallocOptions[ini_name] == "None":
                raise ValueError(
                    f"[quallocOptions] {source_name}_regional_pumping_capacity "
                    f"requires {ini_name} to be a file or a value, not None"
                )
            elif (
                self.iniItems.quallocOptions[f"{source_name}_withdrawal_capacity"]
                != "None"
            ):
                raise ValueError(
                    f"[quallocOptions] set either {source_name}_withdrawal_capacity "
                    f"or {source_name}_regional_pumping_capacity to None"
                )

        # surface water channel properties for the long-term availability; these differ from PCR-GLOBWB
        # clamps and derives the channel length differently
        self.ldd = self.reader.read(
            self.iniItems.routingOptions["lddMap"],
            ncvariable_name(self.iniItems.routingOptions, "lddMap"),
            valuescale="ldd",
        )
        self.ldd = pcr.lddrepair(self.ldd)
        self.channel_gradient = self.reader.read(
            self.iniItems.routingOptions["gradient"],
            ncvariable_name(self.iniItems.routingOptions, "gradient"),
        )
        self.channel_gradient = pcr.max(1.0e-6, self.channel_gradient)
        self.channel_width = self.reader.read(
            self.iniItems.routingOptions["constantChannelWidth"],
            ncvariable_name(self.iniItems.routingOptions, "constantChannelWidth"),
        )
        self.channel_width = pcr.max(5.0, self.channel_width)
        # channel_length [m] = tortuosity * sqrt(cell_area [m2]), tortuosity = 1.3
        self.channel_length = 1.3 * pcr.sqrt(self.cellarea)
        self.mannings_n = self.reader.read(
            self.iniItems.routingOptions["manningsN"],
            ncvariable_name(self.iniItems.routingOptions, "manningsN"),
        )

        # water management: sectors, sources and withdrawals
        sector_names = ["irrigation", "domestic", "industry", "livestock"]
        if "sector_names" in self.iniItems.quallocOptions:
            sector_names = split_option(self.iniItems.quallocOptions["sector_names"])

        source_names = ["groundwater", "surfacewater"]
        if "source_names" in self.iniItems.quallocOptions:
            source_names = split_option(self.iniItems.quallocOptions["source_names"])

        withdrawal_names = ["renewable", "nonrenewable"]
        if "withdrawal_names" in self.iniItems.quallocOptions:
            withdrawal_names = split_option(
                self.iniItems.quallocOptions["withdrawal_names"]
            )

        # allocation zones
        groundwater_allocation_zones = self.reader.read(
            self.iniItems.quallocOptions["groundwater_allocation_zones"],
            ncvariable_name(
                self.iniItems.quallocOptions,
                "groundwater_allocation_zones",
            ),
            valuescale="nominal",
        )
        surfacewater_allocation_zones = self.reader.read(
            self.iniItems.quallocOptions["surfacewater_allocation_zones"],
            ncvariable_name(
                self.iniItems.quallocOptions,
                "surfacewater_allocation_zones",
            ),
            valuescale="nominal",
        )
        desalwater_allocation_zones = self.reader.read(
            self.iniItems.quallocOptions["desalwater_allocation_zones"],
            ncvariable_name(
                self.iniItems.quallocOptions,
                "desalwater_allocation_zones",
            ),
            valuescale="nominal",
        )
        groundwater_allocation_zones = pcr.ifthen(
            self.landmask & (groundwater_allocation_zones != 0),
            groundwater_allocation_zones,
        )
        surfacewater_allocation_zones = pcr.ifthen(
            self.landmask & (surfacewater_allocation_zones != 0),
            surfacewater_allocation_zones,
        )
        desalwater_allocation_zones = pcr.ifthen(
            self.landmask & (desalwater_allocation_zones != 0),
            desalwater_allocation_zones,
        )

        # identical zone maps share one object, so the allocation can combine sources
        # (group_sources_by_zones groups them by object); add new sources here
        allocation_zones = pcr_share_identical_maps(
            {
                "groundwater": groundwater_allocation_zones,
                "surfacewater": surfacewater_allocation_zones,
                "desalwater": desalwater_allocation_zones,
            }
        )
        groundwater_allocation_zones = allocation_zones["groundwater"]
        surfacewater_allocation_zones = allocation_zones["surfacewater"]
        desalwater_allocation_zones = allocation_zones["desalwater"]

        # withdrawal points
        groundwater_withdrawal_points = pcr.ordinal(
            self.reader.read(
                self.iniItems.quallocOptions["groundwater_withdrawal_points"],
                ncvariable_name(
                    self.iniItems.quallocOptions,
                    "groundwater_withdrawal_points",
                ),
            )
        )
        surfacewater_withdrawal_points = pcr.ordinal(
            self.reader.read(
                self.iniItems.quallocOptions["surfacewater_withdrawal_points"],
                ncvariable_name(
                    self.iniItems.quallocOptions,
                    "surfacewater_withdrawal_points",
                ),
            )
        )
        desalwater_withdrawal_points = pcr.ordinal(
            self.reader.read(
                self.iniItems.quallocOptions["desalwater_withdrawal_points"],
                ncvariable_name(
                    self.iniItems.quallocOptions,
                    "desalwater_withdrawal_points",
                ),
            )
        )
        groundwater_withdrawal_points = pcr.cover(groundwater_withdrawal_points, 0)
        surfacewater_withdrawal_points = pcr.cover(surfacewater_withdrawal_points, 0)
        desalwater_withdrawal_points = pcr.cover(desalwater_withdrawal_points, 0)

        # withdrawal capacity
        groundwater_withdrawal_capacity = self.reader.read(
            self.iniItems.quallocOptions["groundwater_withdrawal_capacity"],
            ncvariable_name(
                self.iniItems.quallocOptions,
                "groundwater_withdrawal_capacity",
            ),
        )
        surfacewater_withdrawal_capacity = self.reader.read(
            self.iniItems.quallocOptions["surfacewater_withdrawal_capacity"],
            ncvariable_name(
                self.iniItems.quallocOptions,
                "surfacewater_withdrawal_capacity",
            ),
        )

        states = self.getICs(sector_names, self.initial_state)
        self.initial_state = None

        gross_demand_longterm = {
            sector_name: states[f"gross_demand_longterm_{sector_name}"]
            for sector_name in sector_names
        }

        longterm_potential_withdrawal = {}
        if self.model_flags["groundwater_pumping_capacity_flag"]:
            longterm_potential_withdrawal["groundwater"] = states[
                "groundwater_longterm_potential_withdrawal"
            ]
        if self.model_flags["surfacewater_pumping_capacity_flag"]:
            longterm_potential_withdrawal["surfacewater"] = states[
                "surfacewater_longterm_potential_withdrawal"
            ]

        # weights per water source
        groundwater_update_weight = self.reader.read(
            self.iniItems.quallocOptions["groundwater_update_weight"]
        )
        surfacewater_update_weight = self.reader.read(
            self.iniItems.quallocOptions["surfacewater_update_weight"]
        )

        # weights per sector
        gross_demand_update_weight = {}
        for sector_name in sector_names:
            var = f"{sector_name}_update_weight"
            gross_demand_update_weight[sector_name] = self.reader.read(
                self.iniItems.quallocOptions[var]
            )

        # prioritization: source names including desalinated water use
        source_names_prioritization = source_names.copy()
        if (
            self.model_flags["desalinated_water_use_flag"]
            and "desalwater" not in source_names
        ):
            source_names_prioritization.append("desalwater")

        # by default, all sectors are prioritized per source
        prioritization = {
            source_name: {
                sector_name: pcr.spatial(pcr.scalar(1.00))
                for sector_name in sector_names
            }
            for source_name in source_names_prioritization
        }

        # prioritization from the configuration file (if specified)
        for source_name in source_names_prioritization:
            for sector_name in sector_names:

                key = f"prioritization_{source_name}_{sector_name}"

                if key in self.iniItems.quallocOptions:

                    values = self.reader.read(
                        self.iniItems.quallocOptions[key],
                        ncvariable_name(self.iniItems.quallocOptions, key),
                    )

                    # fill and mask
                    var_out = pcr.cover(
                        values, prioritization[source_name][sector_name]
                    )
                    var_out = pcr.ifthen(self.landmask, var_out)

                    prioritization[source_name][sector_name] = var_out

        self.water_management = water_management(
            landmask=self.landmask,
            cellarea=self.cellarea,
            time_increment=self.iniItems.quallocOptions["time_increment"],
            time_step_length=self.model_time.timeStep,
            desalwater_allocation_zones=desalwater_allocation_zones,
            desalwater_withdrawal_points=desalwater_withdrawal_points,
            groundwater_allocation_zones=groundwater_allocation_zones,
            groundwater_withdrawal_points=groundwater_withdrawal_points,
            groundwater_withdrawal_capacity=groundwater_withdrawal_capacity,
            groundwater_update_weight=groundwater_update_weight,
            groundwater_longterm_storage=states["groundwater_longterm_storage"],
            surfacewater_allocation_zones=surfacewater_allocation_zones,
            surfacewater_withdrawal_points=surfacewater_withdrawal_points,
            surfacewater_withdrawal_capacity=surfacewater_withdrawal_capacity,
            surfacewater_update_weight=surfacewater_update_weight,
            surfacewater_longterm_discharge=states["surfacewater_longterm_discharge"],
            surfacewater_longterm_runoff=states["surfacewater_longterm_runoff"],
            longterm_potential_withdrawal=longterm_potential_withdrawal,
            gross_demand_update_weight=gross_demand_update_weight,
            gross_demand_longterm=gross_demand_longterm,
            total_return_flow_ini=states["total_return_flow"],
            prioritization=prioritization,
            sector_names=sector_names,
            source_names=source_names,
            withdrawal_names=withdrawal_names,
            water_quality_flag=self.model_flags["water_quality_flag"],
            desalinated_water_use_flag=self.model_flags["desalinated_water_use_flag"],
            groundwater_pumping_capacity_flag=self.model_flags[
                "groundwater_pumping_capacity_flag"
            ],
            surfacewater_pumping_capacity_flag=self.model_flags[
                "surfacewater_pumping_capacity_flag"
            ],
        )

        # remove temporary variables
        allocation_zones = None
        groundwater_allocation_zones = None
        surfacewater_allocation_zones = None
        groundwater_withdrawal_points = None
        surfacewater_withdrawal_points = None
        groundwater_withdrawal_capacity = None
        surfacewater_withdrawal_capacity = None
        desalwater_allocation_zones = None
        desalwater_withdrawal_points = None
        gross_demand_update_weight = None
        gross_demand_longterm = None
        prioritization = None
        source_names_prioritization = None
        sector_names = None
        source_names = None
        withdrawal_names = None

        del (
            allocation_zones,
            groundwater_allocation_zones,
            surfacewater_allocation_zones,
            groundwater_withdrawal_points,
            surfacewater_withdrawal_points,
            groundwater_withdrawal_capacity,
            surfacewater_withdrawal_capacity,
            desalwater_allocation_zones,
            desalwater_withdrawal_points,
            gross_demand_update_weight,
            gross_demand_longterm,
            prioritization,
            source_names_prioritization,
            sector_names,
            source_names,
            withdrawal_names,
        )

        # forcing variables for water demand
        self.gross_demand_forcing_vars = {}
        self.net_demand_forcing_vars = {}

        for sector_name in self.water_management.sector_names:
            gross_demand_name = f"{sector_name}grossdemand"
            if gross_demand_name in demand_forcing_variables:
                self.gross_demand_forcing_vars[sector_name] = gross_demand_name

            net_demand_name = f"{sector_name}nettodemand"
            if net_demand_name in demand_forcing_variables:
                self.net_demand_forcing_vars[sector_name] = net_demand_name

        # check for missing sectors
        for sector_name in self.gross_demand_forcing_vars:
            if sector_name not in self.net_demand_forcing_vars:
                self.net_demand_forcing_vars[sector_name] = (
                    self.gross_demand_forcing_vars[sector_name]
                )

        for sector_name in self.net_demand_forcing_vars:
            if sector_name not in self.gross_demand_forcing_vars:
                self.gross_demand_forcing_vars[sector_name] = (
                    self.net_demand_forcing_vars[sector_name]
                )

        lines = [
            "Water demand per sector is associated to the following forcing variables:"
        ]
        lines += [
            f"Gross: {self.gross_demand_forcing_vars[s]!s:>20}; Net: {self.net_demand_forcing_vars[s]!s:>20}"
            for s in self.water_management.sector_names
        ]
        logger.info("\n".join(lines))

        self.forcing_variables = ["groundwater_recharge"] + list(
            dict.fromkeys(
                list(self.gross_demand_forcing_vars.values())
                + list(self.net_demand_forcing_vars.values())
            )
        )

        # water quality thresholds per sector and constituent
        constituent_limits = {}
        for sector_name in self.water_management.sector_names:
            constituent_limits[sector_name] = {}

            for constituent_name in constituent_names:
                var = f"limit_{constituent_name}_{sector_name}"

                if var not in self.iniItems.quallocOptions:
                    raise ValueError(
                        f"[quallocOptions] {var} is missing; set it to None for no limit"
                    )
                limit = self.iniItems.quallocOptions[var]

                if limit == "None":
                    limit = pcr.scalar(unattainable_threshold)
                else:
                    limit = self.reader.read(limit)

                constituent_limits[sector_name][constituent_name] = limit

        self.water_quality = water_quality(
            landmask=self.landmask,
            time_increment=self.iniItems.quallocOptions["time_increment"],
            source_names=self.water_management.source_names,
            constituent_names=constituent_names,
            constituent_limits=constituent_limits,
            quality_update_weight={
                "surfacewater": surfacewater_update_weight,
                "groundwater": groundwater_update_weight,
            },
            surfacewater_longterm_temperature=states[
                "surfacewater_longterm_temperature"
            ],
            groundwater_longterm_temperature=states["groundwater_longterm_temperature"],
            surfacewater_longterm_organic=states["surfacewater_longterm_organic"],
            groundwater_longterm_organic=states["groundwater_longterm_organic"],
            surfacewater_longterm_salinity=states["surfacewater_longterm_salinity"],
            groundwater_longterm_salinity=states["groundwater_longterm_salinity"],
            surfacewater_longterm_pathogen=states["surfacewater_longterm_pathogen"],
            groundwater_longterm_pathogen=states["groundwater_longterm_pathogen"],
        )

        # remove water quality and other temporary variables
        constituent_limits = None
        groundwater_update_weight = None
        surfacewater_update_weight = None

        del (
            constituent_limits,
            groundwater_update_weight,
            surfacewater_update_weight,
        )

        logger.info("Water quality module is activated")

        setattr(self.water_management, "water_quality", self.water_quality)

    def update(
        self,
        irrigationGrossDemand=None,
        domesticGrossDemand=None,
        domesticNettoDemand=None,
        industryGrossDemand=None,
        industryNettoDemand=None,
        livestockGrossDemand=None,
        livestockNettoDemand=None,
        manufactureGrossDemand=None,
        manufactureNettoDemand=None,
        thermoelectricGrossDemand=None,
        thermoelectricNettoDemand=None,
        environmentGrossDemand=None,
        surfacewater_storage=None,
        surfacewater_discharge=None,
        surfacewater_totalrunoff=None,
        groundwater_recharge=None,
        groundwater_storage=None,
        surfacewater_temperature=None,
        surfacewater_organic=None,
        surfacewater_salinity=None,
        surfacewater_pathogen=None,
        groundwater_temperature=None,
        groundwater_organic=None,
        groundwater_salinity=None,
        groundwater_pathogen=None,
    ):

        date = self.model_time._currTimeFull

        # forcing from PCR-GLOBWB, in m/day
        forcing = {
            "groundwater_recharge": groundwater_recharge,
            "irrigationgrossdemand": irrigationGrossDemand,
            "domesticgrossdemand": domesticGrossDemand,
            "domesticnettodemand": domesticNettoDemand,
            "industrygrossdemand": industryGrossDemand,
            "industrynettodemand": industryNettoDemand,
            "livestockgrossdemand": livestockGrossDemand,
            "livestocknettodemand": livestockNettoDemand,
            "manufacturegrossdemand": manufactureGrossDemand,
            "manufacturenettodemand": manufactureNettoDemand,
            "thermoelectricgrossdemand": thermoelectricGrossDemand,
            "thermoelectricnettodemand": thermoelectricNettoDemand,
            "environmentgrossdemand": environmentGrossDemand,
        }
        for forcing_variable in self.forcing_variables:
            # clip to the land mask
            var_out = pcr.ifthen(self.landmask, pcr.cover(forcing[forcing_variable], 0))

            setattr(self, forcing_variable, var_out)

            logger.debug(
                f"information on {forcing_variable} imported from PCR-GLOBWB2 for {date}"
            )

        # forcing: water quality
        constituent_shortterm_quality = {}

        for source_name in self.water_management.source_names:
            constituent_shortterm_quality[source_name] = {}
            for constituent_name in self.water_quality.constituent_names:
                key = f"{source_name}_{constituent_name}"

                var_out = None
                if self.model_flags["water_quality_flag"]:
                    var_out = eval(key)

                if var_out is None:
                    var_out = pcr.spatial(pcr.scalar(0))
                    logger.debug(
                        f"no {source_name} {constituent_name} short-term quality is given for {date}; a value of zero is considered"
                    )
                else:
                    logger.debug(
                        f"information on {source_name} {constituent_name} short-term quality imported from DynQual for {date}"
                    )

                # cover NaN with zero concentration and clip to the land mask
                var_out = pcr.ifthen(self.landmask, pcr.cover(var_out, 0))

                constituent_shortterm_quality[source_name][constituent_name] = var_out
                setattr(self, key, var_out)

        setattr(
            self.water_management.water_quality,
            "constituent_shortterm_quality",
            constituent_shortterm_quality,
        )

        # forcing: water management; desalinated water use (if activated)
        flag_name = "desalinated_water_use_flag"
        file_name = "desalinated_water_use"
        if self.model_flags[flag_name]:

            var_out = self.reader.read(
                self.iniItems.quallocOptions[file_name],
                dateInput=date,
                time_index_method="monthly",
            )

            # clip to the land mask
            var_out = pcr.ifthen(self.landmask, pcr.cover(var_out, 0))

            setattr(self, file_name, var_out)

            logger.debug(f"information on {file_name} read for {date}")

        # regional pumping capacity (if activated)
        for source_name in self.water_management.source_names:
            flag_name = f"{source_name}_pumping_capacity_flag"
            file_name = f"{source_name}_regional_pumping_capacity"

            if self.model_flags[flag_name]:
                # on 1 January, as values are yearly totals; TODO: also handle the first time step if the run
                # does not start on 1 January
                if date.day == 1 and date.month == 1:
                    regional_pumping_capacity = {}

                    # regional pumping capacity and ids
                    for var, valuescale in [
                        ("regional_pumping_limit", None),
                        ("region_ids", "nominal"),
                        ("region_ratios", None),
                    ]:

                        var_out = self.reader.read(
                            self.iniItems.quallocOptions[file_name],
                            var,
                            valuescale=valuescale,
                            dateInput=date,
                            time_index_method="yearly",
                        )

                        # cover NaN with zero and clip to the land mask
                        var_out = pcr.ifthen(self.landmask, pcr.cover(var_out, 0))

                        regional_pumping_capacity[var] = var_out

                    setattr(
                        self,
                        f"{source_name}_pumping_capacity",
                        regional_pumping_capacity,
                    )

                    logger.debug(
                        f"information on {source_name} regional pumping capacity read for {date}"
                    )

        # long-term

        if date.day == 1:

            # update the withdrawal capacity from the regional pumping capacity (if activated)
            for source_name in self.water_management.source_names:
                flag_name = f"{source_name}_pumping_capacity_flag"

                if self.model_flags[flag_name]:
                    # on 1 January, as values are yearly totals; TODO: also handle the first time step if the run
                    # does not start on 1 January
                    if date.day == 1 and date.month == 1:

                        regional_pumping_capacity = getattr(
                            self, f"{source_name}_pumping_capacity"
                        )

                        # withdrawal capacity (m3/day)
                        self.water_management.update_withdrawal_capacity(
                            source_name=source_name,
                            regional_pumping_limit=regional_pumping_capacity[
                                "regional_pumping_limit"
                            ],
                            region_ids=regional_pumping_capacity["region_ids"],
                            region_ratios=regional_pumping_capacity["region_ratios"],
                            days_in_year=self.model_time.daysInYear,
                        )
                    logger.info(
                        f"Pumping capacity is considered to limit {source_name} withdrawals for {date}."
                    )

            # long-term availability for the date (m3/day)
            surfacewater_availability, groundwater_availability = (
                self.water_management.get_longterm_availability_for_date(
                    date=date,
                    ldd=self.ldd,
                    waterdepth=pcr.ifthen(
                        self.landmask, pcr.cover(surfacewater_storage, 0)
                    ),
                    mannings_n=self.mannings_n,
                    channel_gradient=self.channel_gradient,
                    channel_width=self.channel_width,
                    channel_length=self.channel_length,
                    time_step_seconds=vos.secondsPerDay(),
                )
            )

            # long-term gross sectoral water demands for the date (m3/day)
            gross_demand_per_sector = (
                self.water_management.get_longterm_demand_for_date(date=date)
            )

            # allocate the long-term demand to the long-term availability for the date and time increment,
            # returning the met (renewable) and potentially unmet (non-renewable) withdrawal per source
            self.water_management.update_longterm_potential_withdrawals_for_date(
                availability={
                    "surfacewater": surfacewater_availability,
                    "groundwater": groundwater_availability,
                },
                demand=gross_demand_per_sector,
                date=date,
            )

        # the actual renewable and non-renewable withdrawals are initialized with the allocation of the
        # demand to the potential withdrawals, then updated iteratively; unmet demand is passed on to
        # the other sources within the same zone
        source_names_to_be_processed = self.water_management.sources_unmet_demand[:]

        # short-term

        # gross and net demand per sector for the current date
        gross_demand_per_sector = {
            sector_name: pcr.spatial(pcr.scalar(0))
            for sector_name in self.water_management.sector_names
        }
        net_demand_per_sector = {
            sector_name: pcr.spatial(pcr.scalar(0))
            for sector_name in self.water_management.sector_names
        }

        for sector_name in self.water_management.sector_names:
            # add the demand per sector to the gross and net demand (m3/day)
            gross_demand_per_sector[sector_name] = (
                gross_demand_per_sector[sector_name]
                + getattr(self, self.gross_demand_forcing_vars[sector_name])
                * self.cellarea
            )
            net_demand_per_sector[sector_name] = (
                net_demand_per_sector[sector_name]
                + getattr(self, self.net_demand_forcing_vars[sector_name])
                * self.cellarea
            )

        logger.debug(f"Water demand read for {self.model_time._currTimeFull}")

        # pass the water demand to the water management module (m3/day)
        self.water_management.update_water_demand_for_date(
            gross_demand=gross_demand_per_sector,
            net_demand=net_demand_per_sector,
            date=date,
        )

        # allocate the desalinated water use to the selected sectors (domestic and manufacture) (m3/day)
        if self.model_flags["desalinated_water_use_flag"]:
            self.water_management.allocate_desalinated_water_for_date(
                availability=self.desalinated_water_use * self.cellarea, date=date
            )

        # update the potential withdrawals from the short-term gross water demands (m3/day)
        self.water_management.update_shortterm_potential_withdrawals_for_date(date)

        # surface water withdrawal: remove surface water from the potential sources to reuse
        source_name = "surfacewater"
        source_names_to_be_processed.remove(source_name)

        # total potential withdrawal per sector: the sum of the non-renewable and renewable withdrawals (m3/day)
        potential_withdrawal_per_sector = (
            self.water_management.get_total_potential_withdrawal(source_name)
        )

        # surface water availability is the channel storage (m/day)
        surfacewater_available = deepcopy(surfacewater_storage)

        # actual withdrawals: short-term potential surface water withdrawal per sector, based on water
        # quality and the actual surface water availability (m3/day)
        potential_withdrawal_per_sector = self.water_management.update_surfacewater_potential_withdrawals(
            surfacewater_available=surfacewater_available,
            longterm_potential_withdrawal_per_sector=potential_withdrawal_per_sector,
        )

        potential_withdrawal = sum(potential_withdrawal_per_sector.values())

        # actual renewable withdrawals, based on the instantaneous channel storage (m3/day)
        actual_withdrawal = pcr.ifthen(
            pcr.defined(self.ldd),
            pcr.max(
                0,
                pcr.min(potential_withdrawal, surfacewater_available * self.cellarea),
            ),
        )

        # redistribute the renewable withdrawal by sector (m3/day)
        renewable_withdrawal = deepcopy(actual_withdrawal)
        renewable_withdrawal_per_sector = {
            sector_name: actual_withdrawal
            * pcr_return_val_div_zero(
                potential_withdrawal_per_sector[sector_name],
                potential_withdrawal,
                very_small_number,
            )
            for sector_name in self.water_management.sector_names
        }

        # no non-renewable withdrawal: all surface water withdrawals are currently renewable
        nonrenewable_withdrawal = pcr.ifthen(self.landmask, pcr.scalar(0))
        nonrenewable_withdrawal_per_sector = {
            sector_name: nonrenewable_withdrawal
            for sector_name in self.water_management.sector_names
        }

        # set the actual surface water withdrawal and add any unmet demand to the potential
        # non-renewable withdrawal of the remaining allowable sources
        self.water_management.update_withdrawals(
            source_name=source_name,
            renewable_withdrawal_per_sector=renewable_withdrawal_per_sector,
            nonrenewable_withdrawal_per_sector=nonrenewable_withdrawal_per_sector,
            source_names_to_be_processed=source_names_to_be_processed,
            water_available=surfacewater_available * self.cellarea,
            date=self.model_time._currTimeFull,
        )

        # groundwater withdrawal
        source_name = "groundwater"
        source_names_to_be_processed.remove(source_name)

        # total potential withdrawal per sector: the sum of the non-renewable and renewable withdrawals (m3/day)
        potential_withdrawal_per_sector = (
            self.water_management.get_total_potential_withdrawal(source_name)
        )

        # groundwater availability is the groundwater storage (m/day)
        storage = deepcopy(groundwater_storage)
        groundwater_available = deepcopy(storage)

        # actual withdrawals: short-term potential groundwater withdrawal per sector, based on water
        # quality and the actual groundwater availability (m3/period)
        potential_withdrawal_per_sector, groundwater_availability = (
            self.water_management.update_groundwater_potential_withdrawals(
                groundwater_available=groundwater_available,
                longterm_potential_withdrawal_per_sector=potential_withdrawal_per_sector,
                time_step_length=self.model_time.timeStep,
            )
        )

        potential_withdrawal = sum(potential_withdrawal_per_sector.values())

        # actual renewable and non-renewable withdrawals (m3/day)
        renewable_withdrawal = pcr.min(groundwater_availability, potential_withdrawal)

        nonrenewable_withdrawal = pcr.max(
            0, potential_withdrawal - renewable_withdrawal
        )

        # redistribute the renewable withdrawals by sector (m3/day)
        renewable_withdrawal_per_sector = {
            sector_name: renewable_withdrawal
            * pcr_return_val_div_zero(
                potential_withdrawal_per_sector[sector_name],
                potential_withdrawal,
                very_small_number,
            )
            for sector_name in self.water_management.sector_names
        }

        # redistribute the non-renewable withdrawals by sector (m3/day)
        nonrenewable_withdrawal_per_sector = {
            sector_name: nonrenewable_withdrawal
            * pcr_return_val_div_zero(
                potential_withdrawal_per_sector[sector_name],
                potential_withdrawal,
                very_small_number,
            )
            for sector_name in self.water_management.sector_names
        }

        # set the actual groundwater withdrawal and add any unmet demand to the potential
        # non-renewable withdrawal of the remaining allowable sources
        self.water_management.update_withdrawals(
            source_name=source_name,
            renewable_withdrawal_per_sector=renewable_withdrawal_per_sector,
            nonrenewable_withdrawal_per_sector=nonrenewable_withdrawal_per_sector,
            source_names_to_be_processed=source_names_to_be_processed,
            water_available=groundwater_availability,
            date=self.model_time._currTimeFull,
        )

        # water allocation: allocate the actual withdrawals to the demands and get the consumption and
        # return flows
        self.water_management.allocate_withdrawal_to_demand_for_date(
            date=self.model_time._currTimeFull,
            availability={
                "surfacewater": surfacewater_available * self.cellarea,
                "groundwater": groundwater_availability,
            },
        )

        # long-term updating: long-term variables are accumulated over the month and divided by the
        # number of days in the time increment (monthly = 1, daily = 28-31) on the last day, to obtain
        # the monthly average

        # long-term water availability: groundwater storage (m/day), surface water discharge (m3/s)
        # and surface water runoff (m/day)
        self.water_management.update_longterm_availability(
            groundwater_storage=storage,
            surfacewater_discharge=surfacewater_discharge,
            surfacewater_runoff=surfacewater_totalrunoff,
            model_time=self.model_time,
        )

        # long-term gross water demands (m/day)
        self.water_management.update_longterm_demand(model_time=self.model_time)

        # long-term potential withdrawal (m3/day)
        self.water_management.update_longterm_potential_withdrawals(
            model_time=self.model_time
        )

        # long-term water quality (degC, mg/L, cfu/100mL)
        self.water_management.water_quality.update_longterm_quality(
            source_names=self.water_management.source_names,
            model_time=self.model_time,
        )

    def finalize_year(self):

        logger.info(
            f"last day of year {self.model_time.year}: updating water availability, demand and quality"
        )

        self.water_management.update_annual_water_availability()
        self.water_management.update_annual_water_demand()
        self.water_management.water_quality.update_annual_water_quality(
            source_names=self.water_management.source_names
        )

    def getState(self):
        # the dictionaries with monthly maps are shared, not copied: the caller keeps the state
        # for the whole run, and a copy would hold the old maps in memory
        result = self.water_management.getState()
        result.update(self.water_quality.getState())

        return result

    def getICs(self, sector_names, iniConditions=None):

        # during/after spin-up
        if iniConditions is not None:
            return iniConditions["qualloc"]

        options = self.iniItems.quallocOptions

        monthly_states = [
            "groundwater_longterm_storage",
            "surfacewater_longterm_discharge",
            "surfacewater_longterm_runoff",
        ]
        monthly_states += [f"gross_demand_longterm_{name}" for name in sector_names]
        for source_name in ["groundwater", "surfacewater"]:
            if self.model_flags[f"{source_name}_pumping_capacity_flag"]:
                monthly_states.append(f"{source_name}_longterm_potential_withdrawal")

        sources = {name: options[f"{name}_ini"] for name in monthly_states}

        for name in quality_states:
            sources[name] = "0"
            if self.model_flags["water_quality_flag"]:
                if f"{name}_ini" not in options:
                    logger.info(f"no {name}_ini given, using zero")
                sources[name] = options.get(f"{name}_ini", "0")

        year = self.model_time.startTime.year
        months = [datetime.datetime(year, month, 1) for month in range(1, 13)]

        states = {
            "total_return_flow": self.reader.read(options["total_return_flow_ini"])
        }
        for name, source in sources.items():
            # one map per month (%02d in the name), or a single map or value for all months
            if "%" in source:
                states[name] = {
                    date: self.reader.read(source % date.month) for date in months
                }
            else:
                states[name] = dict.fromkeys(months, self.reader.read(source))

        return states
