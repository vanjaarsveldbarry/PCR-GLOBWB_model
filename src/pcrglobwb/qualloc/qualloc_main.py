import datetime
import logging
import os
from copy import deepcopy

import pcraster as pcr

from pcrglobwb.common import basic_functions as bf
from pcrglobwb.common import virtualOS as vos
from pcrglobwb.qualloc.water_management import (
    very_small_number,
    water_management,
    water_management_missing_value,
)
from pcrglobwb.qualloc.water_quality import (
    unattainable_threshold,
    water_quality,
    water_quality_forcing_variables,
)

logger = logging.getLogger(__name__)


NoneType = type(None)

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


def ncvariable_name(section, key, default=None):
    """
ncvariable_name: returns the name of the netCDF variable that holds the entry \
of key in the given configuration section. This is the key itself, or default \
where given, unless the section provides an explicit <key>_ncvariable override; \
PCRaster input ignores the name and is unaffected.
"""

    if isinstance(default, NoneType):
        default = key

    return section.get(f"{key}_ncvariable", default)


def read_monthly_state(entry, dates, input_dir):
    """
read_monthly_state: reads a <name>_ini entry as {date: field} for the given \
dates. The entry is a value or map used for every month, or a path in which \
{month} is replaced by the two-digit month of each date. Cells equal to the \
water management missing value, and every cell if the entry is None, are missing.
"""

    per_month = "{month}" in entry
    fields = {}
    field = None
    for date in dates:
        if per_month or field is None:
            value = vos.readPCRmapClone(
                entry.replace("{month}", f"{date.month:02d}"), input_dir
            )
            if value is None:
                value = pcr.spatial(pcr.scalar(water_management_missing_value))
            value = pcr.scalar(value)
            field = pcr.ifthen(value != water_management_missing_value, value)
        fields[date] = field

    return fields


class qualloc_model:

    def __init__(
        self,
        iniItems,
        start_date,
        time_step_length,
        landmask,
        cellarea,
        model_flags={},
        initial_conditions=None,
    ):

        self.routing_options = iniItems.routingOptions
        self.wm_options = iniItems.waterManagementOptions
        self.wq_options = iniItems.waterQualityOptions
        self.inputpath = iniItems.globalOptions["inputDir"]
        self.statespath = iniItems.endStateDir
        self.landmask = landmask
        self.cellarea = cellarea

        self.model_flags = model_flags

        self.model_flags["water_quality_flag"] = eval(
            self.wq_options.get("water_quality_flag", "False")
        )

        self.model_flags["groundwater_pumping_capacity_flag"] = False
        if (
            "groundwater_regional_pumping_capacity" in self.wm_options
            and self.wm_options["groundwater_regional_pumping_capacity"] != "None"
        ):
            self.model_flags["groundwater_pumping_capacity_flag"] = True

        self.model_flags["surfacewater_pumping_capacity_flag"] = False
        if (
            "surfacewater_regional_pumping_capacity" in self.wm_options
            and self.wm_options["surfacewater_regional_pumping_capacity"] != "None"
        ):
            self.model_flags["surfacewater_pumping_capacity_flag"] = True

        self.model_flags["desalinated_water_use_flag"] = False
        if "desalinated_water_use_flag" in self.wm_options:
            self.model_flags["desalinated_water_use_flag"] = eval(
                self.wm_options["desalinated_water_use_flag"]
            )

        # modules with initial conditions and the section that holds their <name>_ini entries
        self.modules = [
            "water_management",
            "water_quality",
        ]
        self.state_options = {
            "water_management": self.wm_options,
            "water_quality": self.wq_options,
        }
        self.initial_conditions = initial_conditions

        self.start_date = start_date
        self.time_step_length = time_step_length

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
            f"run started at {iniItems._timestamp:%Y-%m-%dT%H.%M.%S} "
            f"from {self.start_date:%Y-%m-%d} using daily time increments"
        )

    def initial_state(self, module, name, monthly=True, default=None):
        """
initial_state: returns the state handed over as initial condition if there is \
one, otherwise reads the <name>_ini entry of the module's configuration section, \
falling back on default if the entry is absent; monthly states are returned \
as {date: field} for the state dates.
"""

        states = self.initial_conditions[module]
        if name not in states:
            entry = self.state_options[module].get(f"{name}_ini", default)
            if entry is None:
                raise KeyError(f"{name}_ini is not set")
            if entry.rstrip("/").endswith((".nc", ".nc4", ".zarr")):
                raise ValueError(
                    f"{name}_ini = {entry}: an initial state is a value, a PCRaster map or, "
                    "for the monthly states, a path with {month}"
                )
            if monthly:
                states[name] = read_monthly_state(
                    entry, self.state_dates, self.inputpath
                )
            else:
                states[name] = vos.readPCRmapClone(entry, self.inputpath)

        return states[name]

    def initialize(self):

        if self.initial_conditions is None:
            self.initial_conditions = {}
        for module in self.modules:
            self.initial_conditions.setdefault(module, {})

        # the long-term states hold one map per month, keyed by the first of the month
        self.state_dates = [
            datetime.datetime(self.start_date.year, month, 1) for month in range(1, 13)
        ]

        # states handed over by a previous spin-up cycle are keyed by that cycle's dates
        for states in self.initial_conditions.values():
            for name, value in states.items():
                if isinstance(value, dict):
                    by_month = {date.month: field for date, field in value.items()}
                    states[name] = {
                        date: by_month[date.month] for date in self.state_dates
                    }

        # surface water channel properties for the long-term availability; these differ from PCR-GLOBWB
        # clamps and derives the channel length differently
        if self.routing_options.get("constantChannelWidth", "None") == "None":
            raise ValueError("QUAlloc requires [routingOptions] constantChannelWidth")
        self.ldd = pcr.lddrepair(
            vos.readPCRmapClone(
                self.routing_options["lddMap"], self.inputpath, isLddMap=True
            )
        )
        self.channel_gradient = pcr.max(
            1.0e-6,
            vos.readPCRmapClone(self.routing_options["gradient"], self.inputpath),
        )
        self.channel_width = pcr.max(
            5.0,
            vos.readPCRmapClone(
                self.routing_options["constantChannelWidth"], self.inputpath
            ),
        )
        # channel_length [m] = tortuosity * sqrt(cell_area [m2]), tortuosity = 1.3
        self.channel_length = 1.3 * pcr.sqrt(self.cellarea)
        self.mannings_n = vos.readPCRmapClone(
            self.routing_options["manningsN"], self.inputpath
        )

        # water management: sectors, sources and withdrawals
        sector_names = ["irrigation", "domestic", "industry", "livestock"]
        if "sector_names" in self.wm_options:
            sector_names = bf.convert_string_to_input(
                self.wm_options["sector_names"], str
            )

        source_names = ["groundwater", "surfacewater"]
        if "source_names" in self.wm_options:
            source_names = bf.convert_string_to_input(
                self.wm_options["source_names"], str
            )

        withdrawal_names = ["renewable", "nonrenewable"]
        if "withdrawal_names" in self.wm_options:
            withdrawal_names = bf.convert_string_to_input(
                self.wm_options["withdrawal_names"], str
            )

        def read_option(key, isNomMap=False):
            return vos.readPCRmapClone(
                self.wm_options[key],
                self.inputpath,
                isNomMap=isNomMap,
                varName=ncvariable_name(self.wm_options, key),
            )

        # allocation zones
        allocation_zones = {}
        for source_name in ("groundwater", "surfacewater", "desalwater"):
            zones = read_option(f"{source_name}_allocation_zones", isNomMap=True)
            allocation_zones[source_name] = pcr.ifthen(
                self.landmask & (zones != 0), zones
            )

        # identical zone maps share one object, so the allocation can combine sources
        # (group_sources_by_zones groups them by object); add new sources here
        allocation_zones = bf.pcr_share_identical_maps(allocation_zones)
        groundwater_allocation_zones = allocation_zones["groundwater"]
        surfacewater_allocation_zones = allocation_zones["surfacewater"]
        desalwater_allocation_zones = allocation_zones["desalwater"]

        # withdrawal points
        (
            groundwater_withdrawal_points,
            surfacewater_withdrawal_points,
            desalwater_withdrawal_points,
        ) = (
            pcr.cover(
                pcr.ordinal(
                    read_option(f"{source_name}_withdrawal_points", isNomMap=True)
                ),
                0,
            )
            for source_name in ("groundwater", "surfacewater", "desalwater")
        )

        # withdrawal capacity
        groundwater_withdrawal_capacity = read_option("groundwater_withdrawal_capacity")
        surfacewater_withdrawal_capacity = read_option(
            "surfacewater_withdrawal_capacity"
        )

        # long-term groundwater storage (m at the end of the day), surface water discharge (m3/s) and
        # total runoff (m/day)
        for name in (
            "groundwater_longterm_storage",
            "surfacewater_longterm_discharge",
            "surfacewater_longterm_runoff",
        ):
            self.initial_state("water_management", name)
        self.initial_state("water_management", "total_return_flow", monthly=False)

        # long-term gross sectoral water demand (m/day)
        gross_demand_longterm = {
            sector_name: self.initial_state(
                "water_management", f"gross_demand_longterm_{sector_name}"
            )
            for sector_name in sector_names
        }

        # long-term potential withdrawal per source (m3/day)
        longterm_potential_withdrawal = {
            source_name: self.initial_state(
                "water_management", f"{source_name}_longterm_potential_withdrawal"
            )
            for source_name in ("groundwater", "surfacewater")
            if self.model_flags[f"{source_name}_pumping_capacity_flag"]
        }

        # weights per water source
        groundwater_update_weight = read_option("groundwater_update_weight")
        surfacewater_update_weight = read_option("surfacewater_update_weight")

        # weights per sector
        gross_demand_update_weight = {
            sector_name: read_option(f"{sector_name}_update_weight")
            for sector_name in sector_names
        }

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

                if key in self.wm_options:

                    values = read_option(key)

                    # fill and mask
                    var_out = pcr.cover(
                        values, prioritization[source_name][sector_name]
                    )
                    var_out = pcr.ifthen(self.landmask, var_out)

                    prioritization[source_name][sector_name] = var_out

        self.water_management = water_management(
            landmask=self.landmask,
            cellarea=self.cellarea,
            time_increment=self.wm_options["time_increment"],
            time_step_length=self.time_step_length,
            desalwater_allocation_zones=desalwater_allocation_zones,
            desalwater_withdrawal_points=desalwater_withdrawal_points,
            groundwater_allocation_zones=groundwater_allocation_zones,
            groundwater_withdrawal_points=groundwater_withdrawal_points,
            groundwater_withdrawal_capacity=groundwater_withdrawal_capacity,
            groundwater_update_weight=groundwater_update_weight,
            groundwater_longterm_storage=self.initial_conditions["water_management"][
                "groundwater_longterm_storage"
            ],
            surfacewater_allocation_zones=surfacewater_allocation_zones,
            surfacewater_withdrawal_points=surfacewater_withdrawal_points,
            surfacewater_withdrawal_capacity=surfacewater_withdrawal_capacity,
            surfacewater_update_weight=surfacewater_update_weight,
            surfacewater_longterm_discharge=self.initial_conditions["water_management"][
                "surfacewater_longterm_discharge"
            ],
            surfacewater_longterm_runoff=self.initial_conditions["water_management"][
                "surfacewater_longterm_runoff"
            ],
            longterm_potential_withdrawal=longterm_potential_withdrawal,
            gross_demand_update_weight=gross_demand_update_weight,
            gross_demand_longterm=gross_demand_longterm,
            total_return_flow_ini=self.initial_conditions["water_management"][
                "total_return_flow"
            ],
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

        # water quality: standard constituents
        constituent_names = ["temperature", "organic", "salinity", "pathogen"]

        # water quality thresholds per sector and constituent
        constituent_limits = {}
        for sector_name in self.water_management.sector_names:
            constituent_limits[sector_name] = {}

            for constituent_name in constituent_names:
                var = f"limit_{constituent_name}_{sector_name}"

                if var in self.wq_options:
                    limit = self.wq_options[var]
                else:
                    limit = None
                    logger.info(
                        f"A threshold value for {constituent_name} was not specified, an unattainable value of {unattainable_threshold} is assigned."
                    )

                # replace None with an unreachable threshold
                if limit == "None":
                    limit = str(unattainable_threshold)

                # the netCDF file and variable must have the same name
                ncvariable = os.path.basename(limit).split(".")[0]

                limit = vos.readPCRmapClone(limit, self.inputpath, varName=ncvariable)

                constituent_limits[sector_name][constituent_name] = limit

        # long-term water quality (degC, mg/L, cfu/100mL), zero if not specified or not evaluated
        zero = pcr.spatial(pcr.scalar(0))
        for source_name in self.water_management.source_names:
            for constituent_name in constituent_names:
                var = f"{source_name}_longterm_{constituent_name}"

                if not self.model_flags["water_quality_flag"]:
                    self.initial_conditions["water_quality"][var] = {
                        date: zero for date in self.state_dates
                    }
                    continue

                if (
                    f"{var}_ini" not in self.wq_options
                    and var not in self.initial_conditions["water_quality"]
                ):
                    logger.info(
                        f"Long-term {constituent_name} for {source_name} source was not specified, a value of zero is assigned."
                    )
                self.initial_state("water_quality", var, default="0")

        # short-term water quality forcing information
        self.water_quality_forcing_info = {}

        for source_name in self.water_management.source_names:
            for constituent_name in constituent_names:
                var = f"{source_name}_{constituent_name}"

                # whether the constituent has short-term water quality data
                if self.model_flags["water_quality_flag"]:
                    if f"{var}_ncfile" in self.wq_options:
                        ncfilename = self.wq_options[f"{var}_ncfile"]
                    else:
                        ncfilename = "0.0"
                        logger.info(
                            f"Concentration values of {constituent_name} for {source_name} source were not specified, a value of zero is assigned."
                        )

                # zero concentrations if water quality is not evaluated
                else:
                    ncfilename = "0.0"

                self.water_quality_forcing_info[var] = {
                    "ncfilename": ncfilename,
                    "ncvariable": water_quality_forcing_variables[var],
                    "inputpath": self.inputpath,
                }

        self.water_quality = water_quality(
            landmask=self.landmask,
            time_increment=self.wm_options["time_increment"],
            source_names=self.water_management.source_names,
            constituent_names=constituent_names,
            constituent_limits=constituent_limits,
            quality_update_weight={
                "surfacewater": surfacewater_update_weight,
                "groundwater": groundwater_update_weight,
            },
            surfacewater_longterm_temperature=self.initial_conditions["water_quality"][
                "surfacewater_longterm_temperature"
            ],
            groundwater_longterm_temperature=self.initial_conditions["water_quality"][
                "groundwater_longterm_temperature"
            ],
            surfacewater_longterm_organic=self.initial_conditions["water_quality"][
                "surfacewater_longterm_organic"
            ],
            groundwater_longterm_organic=self.initial_conditions["water_quality"][
                "groundwater_longterm_organic"
            ],
            surfacewater_longterm_salinity=self.initial_conditions["water_quality"][
                "surfacewater_longterm_salinity"
            ],
            groundwater_longterm_salinity=self.initial_conditions["water_quality"][
                "groundwater_longterm_salinity"
            ],
            surfacewater_longterm_pathogen=self.initial_conditions["water_quality"][
                "surfacewater_longterm_pathogen"
            ],
            groundwater_longterm_pathogen=self.initial_conditions["water_quality"][
                "groundwater_longterm_pathogen"
            ],
        )

        # remove water quality and other temporary variables
        constituent_limits = None
        constituent_names = None
        groundwater_update_weight = None
        surfacewater_update_weight = None

        del (
            constituent_limits,
            constituent_names,
            groundwater_update_weight,
            surfacewater_update_weight,
        )

        logger.info("Water quality module is activated")

        setattr(self.water_management, "water_quality", self.water_quality)

    def update(
        self,
        model_time,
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
        online_coupling_to_quality=False,
        surfacewater_temperature=None,
        surfacewater_organic=None,
        surfacewater_salinity=None,
        surfacewater_pathogen=None,
        groundwater_temperature=None,
        groundwater_organic=None,
        groundwater_salinity=None,
        groundwater_pathogen=None,
    ):

        date = model_time.currTimeFull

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

                # value if the dataset is available
                if self.model_flags["water_quality_flag"]:

                    # stand-alone QUAlloc
                    if not online_coupling_to_quality:
                        info = self.water_quality_forcing_info[key]
                        var_out = vos.readPCRmapClone(
                            info["ncfilename"],
                            info["inputpath"],
                            varName=info["ncvariable"],
                            dateInput=date,
                            useDoy="daily",
                        )
                        logger.debug(
                            f"information on {source_name} {constituent_name} short-term quality read for {date}"
                        )

                    # coupled QUAlloc (DynQual)
                    else:
                        var_out = eval(key)

                        # zeros if the variable is None
                        if var_out is None:
                            var_out = pcr.spatial(pcr.scalar(0))
                            logger.debug(
                                f"no {source_name} {constituent_name} short-term quality is given for {date}; a value of zero is considered"
                            )
                        else:
                            logger.debug(
                                f"information on {source_name} {constituent_name} short-term quality imported from DynQual for {date}"
                            )

                # zero if the dataset is not available
                else:
                    var_out = pcr.spatial(pcr.scalar(0))
                    logger.debug(
                        f"no {source_name} {constituent_name} short-term quality is given for {date}; a value of zero is considered"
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
        if self.model_flags[flag_name] and (
            date.day == 1 or not hasattr(self, file_name)
        ):

            var_out = vos.readPCRmapClone(
                self.wm_options[file_name],
                self.inputpath,
                varName=file_name,
                dateInput=date,
                useDoy="monthly",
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
                    for var, convert in [
                        ("regional_pumping_limit", pcr.scalar),
                        ("region_ids", pcr.nominal),
                        ("region_ratios", pcr.scalar),
                    ]:

                        var_out = convert(
                            vos.readPCRmapClone(
                                self.wm_options[file_name],
                                self.inputpath,
                                varName=var,
                                dateInput=date,
                                useDoy="yearly",
                            )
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
                            time_step_length=self.time_step_length,
                            date=date,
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
                    time_step_seconds=bf.secondsPerDay(),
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

        logger.debug(f"Water demand read for {date}")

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
            * bf.pcr_return_val_div_zero(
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
            date=date,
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
                time_step_length=self.time_step_length,
            )
        )

        potential_withdrawal = sum(potential_withdrawal_per_sector.values())

        # actual renewable and non-renewable withdrawals (m3/day)
        renewable_withdrawal = pcr.min(groundwater_availability, potential_withdrawal)

        nonrenewable_withdrawal = pcr.max(
            0, potential_withdrawal - renewable_withdrawal
        )

        renewable_withdrawal /= self.time_step_length
        nonrenewable_withdrawal /= self.time_step_length

        # redistribute the renewable withdrawals by sector (m3/day)
        renewable_withdrawal_per_sector = {
            sector_name: renewable_withdrawal
            * bf.pcr_return_val_div_zero(
                potential_withdrawal_per_sector[sector_name],
                potential_withdrawal,
                very_small_number,
            )
            for sector_name in self.water_management.sector_names
        }

        # redistribute the non-renewable withdrawals by sector (m3/day)
        nonrenewable_withdrawal_per_sector = {
            sector_name: nonrenewable_withdrawal
            * bf.pcr_return_val_div_zero(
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
            date=date,
        )

        # water allocation: allocate the actual withdrawals to the demands and get the consumption and
        # return flows
        self.water_management.allocate_withdrawal_to_demand_for_date(
            date=date,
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
            date=date,
        )

        # long-term gross water demands (m/day)
        self.water_management.update_longterm_demand(date=date)

        # long-term potential withdrawal (m3/day)
        self.water_management.update_longterm_potential_withdrawals(date=date)

        # long-term water quality (degC, mg/L, cfu/100mL)
        self.water_management.water_quality.update_longterm_quality(
            source_names=self.water_management.source_names,
            date=date,
        )

    def finalize_year(self, model_time):

        logger.info(
            f"last day of year {model_time.year}: updating water availability, demand and quality"
        )

        self.water_management.update_annual_water_availability()
        self.water_management.update_annual_water_demand()
        self.water_management.water_quality.update_annual_water_quality(
            source_names=self.water_management.source_names
        )

        # write the final states as the new initial conditions
        logger.info(f"last day of year {model_time.year}: writing states")

        self.update_initial_conditions(model_time.currTimeFull)
        self.report_initial_conditions(model_time.currTimeFull)

    def update_initial_conditions(self, date):
        """
        update_initial_conditions: function that updates the initial conditions from \
        the different modules that are required to start with a warm state.
        Returns None
        """

        for module_name in self.modules:

            # first get the states of the present module
            if module_name != "water_quality":
                state_info = getattr(self, module_name).get_final_conditions()
            else:
                state_info = self.water_management.water_quality.get_final_conditions()

            if module_name not in self.initial_conditions:
                self.initial_conditions[module_name] = {}

            for key, value in state_info.items():
                self.initial_conditions[module_name][key] = value

        logger.info(f"Initial conditions updated for {date}")

    def report_initial_conditions(self, date):
        """
report_initial_conditions: writes the states as PCRaster maps to the end-state \
directory, named <name>_<date>.map or, for monthly states, \
<name>_month<MM>_<date>.map so that <name>_ini can point at \
<name>_month{month}_<date>.map.
"""

        date_str = f"{date:%Y-%m-%d}"
        for module_name, states in self.initial_conditions.items():
            # constant zero when water quality is not evaluated, and not read on a restart
            if (
                module_name == "water_quality"
                and not self.model_flags["water_quality_flag"]
            ):
                continue
            for name, value in states.items():
                if isinstance(value, dict):
                    for state_date, field in value.items():
                        vos.writePCRmapToDir(
                            field,
                            f"{name}_month{state_date.month:02d}_{date_str}.map",
                            self.statespath,
                        )
                else:
                    vos.writePCRmapToDir(
                        value, f"{name}_{date_str}.map", self.statespath
                    )

        logger.info(f"Reported initial conditions for {date}")
