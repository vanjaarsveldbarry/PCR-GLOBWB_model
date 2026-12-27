#!/usr/bin/env bash
set -euo pipefail

# Global 30 arcmin PCR-GLOBWB run with the ISIMIP3a (histsoc) inputs, as a single clone.
# As it is, this is a short test; run_isimip_30arcminutes.sh uses it for the full period.
#
# All settings can be changed from outside, e.g. for a test of the Rhine and Meuse only:
#   CLONE_MAP=<data>/input/CATALOGUE/TEST_CASES/rhine/clone_maps/rhine_30arcminutes.mask \
#   OUTPUT_DIR=<somewhere> ./dev_isimip_30arcminutes.sh

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../../.." && pwd)"
DATA_DIR="$(cd "$REPO_ROOT/../../data" && pwd)"

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
# the forcing covers 1979-2019
START_DATE="${START_DATE:-2000-01-01}"
END_DATE="${END_DATE:-2000-01-07}"

# all initial states are 0.001 (see the ini file), so use spin-up years for any run that is to be analysed
SPINUP_YEARS="${SPINUP_YEARS:-0}"

# earlier output in this folder is overwritten
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_DIR/output/isimip_dev/30arcminutes_global}"

# clone map and land mask, without .map; the default is made below
CLONE_MAP="${CLONE_MAP:-}"

# made by data_catalogue/build.py
INPUT_DIR="$DATA_DIR/input/CATALOGUE/GLOBAL_INPUTS"
FORCING_DIR="$INPUT_DIR/forcing/gswp3-w5e5"

# ---------------------------------------------------------------------------
# land mask: all DDM30 cells with land
# ---------------------------------------------------------------------------
if [[ -z "$CLONE_MAP" ]]; then
    CLONE_MAP="$DATA_DIR/input/isimip/preprocessed/clone_maps/landmask_isimip_30arcminutes"
    pixi run --manifest-path "$REPO_ROOT/pixi.toml" \
        python "$CONFIG_DIR/make_landmask.py" \
        "$INPUT_DIR/30arcminutes/routing/lddsound.map" \
        "$INPUT_DIR/30arcminutes/routing/cell_area.nc" \
        "$CLONE_MAP.map"
fi

# ---------------------------------------------------------------------------
# PCR-GLOBWB
# ---------------------------------------------------------------------------
pixi run --manifest-path "$REPO_ROOT/pixi.toml" \
    python "$REPO_ROOT/model/deterministic_runner_with_arguments.py" \
    "$CONFIG_DIR/pcrglobwb_isimip_30arcminutes.ini" \
    -mod "$OUTPUT_DIR" \
    -mid "$INPUT_DIR" \
    -clonemap "$CLONE_MAP" \
    -sd "$START_DATE" \
    -ed "$END_DATE" \
    -num_of_sp_years "$SPINUP_YEARS" \
    -pff "$FORCING_DIR/pr_1979-2019.nc" \
    -tff "$FORCING_DIR/tas_1979-2019.nc" \
    -presff "$FORCING_DIR/ps_1979-2019.nc" \
    -windff "$FORCING_DIR/sfcwind_1979-2019.nc" \
    -swradff "$FORCING_DIR/rsds_1979-2019.nc" \
    -relhumff "$FORCING_DIR/hurs_1979-2019.nc"
