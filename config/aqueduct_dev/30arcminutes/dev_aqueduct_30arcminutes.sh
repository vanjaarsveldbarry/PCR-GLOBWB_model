#!/usr/bin/env bash
set -euo pipefail

# 30 arcmin equivalent of dev_aqueduct_5arcminutes.sh. The whole world runs as a single clone.

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../../.." && pwd)"

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
DATA_DIR="$(cd "$REPO_ROOT/../../data" && pwd)"

START_DATE=2000-01-01
END_DATE=2000-01-07

# all initial states are 0.001 (see the ini file), so use spin-up years for any run that is to be analysed
SPINUP_YEARS=0

# global_30min/: the 30 arcmin versions of the aqueduct 2021 inputs
# global_30min_from_gmd_paper_input/: only for the few inputs that have no newer 30 arcmin version
INPUT_DIR=/scratch/depfg/sutan101/data/pcrglobwb_input_arise/develop
OUTPUT_DIR="$DATA_DIR/output/aqueduct_dev/30arcminutes_global"

# all land cells (for a quick test: global_30min/cloneMaps/RhineMeuse30min.landmask)
CLONE_MAP="global_30min/cloneMaps/landmask_global_30min"

# the same forcing as the 5 arcmin run (1979-2019)
FORCING_DIR=/scratch/depfg/7006713/isimip_data_catalogue/isimip_parameterization/data_catalogue/CATALOGUE/GLOBAL_INPUTS/forcing/gswp3-w5e5

# ---------------------------------------------------------------------------
# PCR-GLOBWB (earlier output in OUTPUT_DIR is overwritten)
# ---------------------------------------------------------------------------
pixi run --manifest-path "$REPO_ROOT/pixi.toml" \
    python "$REPO_ROOT/model/deterministic_runner_with_arguments.py" \
    "$CONFIG_DIR/pcrglobwb_aqueduct_30arcminutes.ini" \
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
