#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../../.." && pwd)"

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
DATA_DIR="$(cd "$REPO_ROOT/../../data" && pwd)"

START_DATE=2000-01-01
END_DATE=2000-01-07
SPINUP_YEARS=0

INPUT_DIR="$DATA_DIR/input/aqueduct/input"
OUTPUT_DIR="$DATA_DIR/output/aqueduct_dev/5arcminutes_M29"

# M29: Arctic islands (45-66E, 79-82N), the smallest clone (36 x 252 cells, 1160 active)
CLONE_MAP="general/cloneMaps/global_parallelization/mask_M29"

# the aqueduct inputs have no meteorological forcing, so take it from the catalogue (1979-2019)
FORCING_DIR=/scratch/depfg/7006713/isimip_data_catalogue/isimip_parameterization/data_catalogue/CATALOGUE/GLOBAL_INPUTS/forcing/gswp3-w5e5

# states at the end of the day before START_DATE (see aqueduct/states/notes.txt for available dates)
STATE_DIR="$DATA_DIR/input/aqueduct/states/gswp3-w5e5/historical-reference/begin_from_1960/global/states"
STATE_DATE=1999-12-31

# ---------------------------------------------------------------------------
# PCR-GLOBWB (earlier output in OUTPUT_DIR is overwritten)
# ---------------------------------------------------------------------------
pixi run --manifest-path "$REPO_ROOT/pixi.toml" \
    python "$REPO_ROOT/model/deterministic_runner_with_arguments.py" \
    "$CONFIG_DIR/pcrglobwb_aqueduct_5arcminutes.ini" \
    -mod "$OUTPUT_DIR" \
    -mid "$INPUT_DIR" \
    -clonemap "$CLONE_MAP" \
    -sd "$START_DATE" \
    -ed "$END_DATE" \
    -num_of_sp_years "$SPINUP_YEARS" \
    -misd "$STATE_DIR" \
    -dfis "$STATE_DATE" \
    -pff "$FORCING_DIR/pr_1979-2019.nc" \
    -tff "$FORCING_DIR/tas_1979-2019.nc" \
    -presff "$FORCING_DIR/ps_1979-2019.nc" \
    -windff "$FORCING_DIR/sfcwind_1979-2019.nc" \
    -swradff "$FORCING_DIR/rsds_1979-2019.nc" \
    -relhumff "$FORCING_DIR/hurs_1979-2019.nc"
